use super::*;
use crate::constants::{GIB, MIB};

#[test]
fn sub_1b_fits_comfortably_within_ios_jetsam_budget() {
    let ios_jetsam_budget = 3_500 * MIB;
    let fit = evaluate_model_fitness(
        "Qwen3.5-0.8B-MLX-4bit",
        652_092_491,
        Some(24),
        ios_jetsam_budget,
    );
    assert_eq!(fit.verdict, FitnessVerdict::Fit);
    assert!(fit.can_load());
    assert_eq!(fit.shortfall_bytes, 0);
}

#[test]
fn eight_b_and_nine_b_exceed_ios_jetsam_budget() {
    let ios_jetsam_budget = 3_600 * MIB;
    let fit_8b = evaluate_model_fitness(
        "Meta-Llama-3.1-8B-Instruct-4bit",
        4_519_050_537,
        Some(32),
        ios_jetsam_budget,
    );
    assert_eq!(fit_8b.verdict, FitnessVerdict::Oom);
    assert!(!fit_8b.can_load());
    assert!(fit_8b.shortfall_bytes > 0);

    let fit_9b = evaluate_model_fitness(
        "Qwen3.5-9B-MLX-4bit",
        5_971_042_081,
        Some(40),
        ios_jetsam_budget,
    );
    assert_eq!(fit_9b.verdict, FitnessVerdict::Oom);
    assert!(!fit_9b.can_load());
    assert!(fit_9b.shortfall_bytes > 0);
}

#[test]
fn eight_b_loads_on_8gib_and_16gib_desktop_budgets() {
    let fit_8gib = evaluate_model_fitness("edge0-8b", 4_572_765_449, Some(32), 8 * GIB);
    assert!(fit_8gib.can_load());
    assert!(matches!(
        fit_8gib.verdict,
        FitnessVerdict::Fit | FitnessVerdict::Tight
    ));

    let fit_16gib = evaluate_model_fitness("edge0-8b", 4_572_765_449, Some(32), 16 * GIB);
    assert_eq!(fit_16gib.verdict, FitnessVerdict::Fit);
    assert!(fit_16gib.can_load());

    let fit_ios = evaluate_model_fitness("edge0-8b", 4_572_765_449, Some(32), 3_500 * MIB);
    assert_eq!(fit_ios.verdict, FitnessVerdict::Oom);
    assert!(!fit_ios.can_load());
}

#[test]
fn load_budget_from_adds_resident_weight_and_caps_at_total() {
    let total = 8 * GIB;
    let avail = 2_800_000_000;
    let mounted = 652_092_491;
    assert_eq!(load_budget_from(total, avail, mounted), avail + mounted);
    assert_eq!(load_budget_from(total, total, mounted), total);
    assert_eq!(load_budget_from(0, 0, 0), MIB);
}

#[test]
fn os_and_cloud_models_always_fit_with_zero_resident_bytes() {
    let os_fit = evaluate_model_fitness("os/apple_foundation_models", 0, None, 2 * GIB);
    assert_eq!(os_fit.verdict, FitnessVerdict::Fit);
    assert_eq!(os_fit.resident_weight_bytes, 0);

    let cloud_fit = evaluate_model_fitness("cloud:openai:gpt-5", 0, None, 2 * GIB);
    assert_eq!(cloud_fit.verdict, FitnessVerdict::Fit);
    assert_eq!(cloud_fit.resident_weight_bytes, 0);
}

#[test]
fn moe_spec_evaluates_resident_spine_plus_slot_pool_and_preserves_capability_score() {
    let ios_budget = 3_500 * MIB;
    let arch = infer_fitness_archetype("edge0-8b", 4_572_765_449, Some(20));
    let mut moe_spec = build_model_spec_from_archetype(arch);
    moe_spec.dims.hidden_size = 2048;
    for layer in &mut moe_spec.layers {
        layer.mlp = MlpKind::Moe;
    }
    moe_spec.mlp_cfgs = vec![MlpSpec::Moe(crate::spec::MoeSpec {
        n_routed: crate::types::ExpertCount::new(64),
        top_k: crate::types::ExpertCount::new(4),
        shared: None,
        intermediate: 1408,
        act: ActKind::Swiglu,
        routing: crate::spec::RoutingSpec::SoftmaxTopK(Box::new(crate::spec::SoftmaxTopKSpec {
            norm_topk: true,
        })),
        layout: crate::spec::ExpertLayout::Stacked,
    })];

    let resident = effective_resident_weight_bytes_for_spec(4_572_765_449, Some(&moe_spec));
    assert!(
        resident < 2 * GIB,
        "MoE resident spine + 1 GiB SlotPool should be < 2 GiB, got {resident}"
    );

    let fit =
        evaluate_model_fitness_with_spec("edge0-8b", 4_572_765_449, Some(&moe_spec), ios_budget);
    assert_eq!(fit.verdict, FitnessVerdict::Fit);
    assert!(fit.can_load());
    assert!(
        fit.capability_score >= 410,
        "MoE 8B model must retain its 8B capability score (>= 410), got {}",
        fit.capability_score
    );

    let fit_tight_ios =
        evaluate_model_fitness_with_spec("edge0-8b", 4_572_765_449, Some(&moe_spec), 1_850 * MIB);
    assert!(
        fit_tight_ios.can_load(),
        "MoE 8B model must still load via min_moe_resident fallback under 1.85 GiB iOS budget"
    );
    assert!(fit_tight_ios.capability_score >= 410);
}

#[test]
fn capability_score_is_strictly_monotonic_from_sub_1b_through_145b_frontier() {
    let budget = 256 * GIB;
    let ladder = [
        ("qwen3.5-0.8b", 652_092_491_u64),
        ("qwen3.5-2b", 1_550_000_000_u64),
        ("qwen3.5-4b", 2_650_000_000_u64),
        ("edge0-8b", 4_572_765_449_u64),
        ("qwen3.5-14b", 9_000_000_000_u64),
        ("edge0-35b", 19_250_000_000_u64),
        ("edge0-120b", 98_204_726_886_u64),
        ("edge0-145b", 114_106_531_020_u64),
    ];

    let mut prev_disk_score = 0_u32;
    let mut prev_name_score = 0_u32;
    for (id, weight_bytes) in ladder {
        let fit_disk = evaluate_model_fitness(id, weight_bytes, None, budget);
        let fit_name = evaluate_model_fitness(id, 0, None, budget);
        assert!(
            fit_disk.capability_score > prev_disk_score,
            "expected strictly monotonic disk capability_score for {id}: {} <= {prev_disk_score}",
            fit_disk.capability_score
        );
        assert!(
            fit_name.capability_score > prev_name_score,
            "expected strictly monotonic name capability_score for {id}: {} <= {prev_name_score}",
            fit_name.capability_score
        );
        if weight_bytes >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES {
            assert!(
                fit_disk.capability_score >= 500,
                "frontier model {id} must score >= 500 (never 50), got {}",
                fit_disk.capability_score
            );
            assert!(fit_disk.is_frontier);
            assert!(fit_name.capability_score >= 500);
            assert!(fit_name.is_frontier);
        }
        prev_disk_score = fit_disk.capability_score;
        prev_name_score = fit_name.capability_score;
    }

    let unnamed_24g = evaluate_model_fitness("custom-latent-pack-a", 24 * GIB, None, budget);
    let unnamed_91g = evaluate_model_fitness("custom-latent-pack-b", 91 * GIB, None, budget);
    let unnamed_106g = evaluate_model_fitness("custom-latent-pack-c", 106 * GIB, None, budget);
    assert!(unnamed_24g.capability_score >= 500);
    assert!(unnamed_91g.capability_score > unnamed_24g.capability_score);
    assert!(unnamed_106g.capability_score > unnamed_91g.capability_score);
}

#[test]
fn evaluate_model_fitness_with_resident_floor_handles_streamed_packs_across_budgets() {
    let pack_bytes = 98 * GIB;
    let lowram_floor = 984 * MIB;
    let model_id = "custom-strata-pack-neutral";

    let without_floor =
        evaluate_model_fitness_with_resident_floor(model_id, pack_bytes, None, None, 3_584 * MIB);
    assert_eq!(without_floor.verdict, FitnessVerdict::Oom);
    assert!(!without_floor.can_load());

    let desktop_fit = evaluate_model_fitness_with_resident_floor(
        model_id,
        pack_bytes,
        None,
        Some(lowram_floor),
        250 * GIB,
    );
    assert_eq!(desktop_fit.verdict, FitnessVerdict::Fit);
    assert!(desktop_fit.can_load());
    assert!(desktop_fit.is_frontier);
    assert!(desktop_fit.capability_score >= 600);

    let mobile_3_5g = evaluate_model_fitness_with_resident_floor(
        model_id,
        pack_bytes,
        None,
        Some(lowram_floor),
        3_584 * MIB,
    );
    assert_eq!(mobile_3_5g.verdict, FitnessVerdict::Tight);
    assert!(mobile_3_5g.can_load());
    assert_eq!(mobile_3_5g.resident_weight_bytes, lowram_floor);
    assert_eq!(mobile_3_5g.capability_score, desktop_fit.capability_score);
    assert!(mobile_3_5g.is_frontier);

    let mobile_2_2g = evaluate_model_fitness_with_resident_floor(
        model_id,
        pack_bytes,
        None,
        Some(lowram_floor),
        2_252 * MIB,
    );
    assert_eq!(mobile_2_2g.verdict, FitnessVerdict::Tight);
    assert!(mobile_2_2g.can_load());

    let tiny_1_4g = evaluate_model_fitness_with_resident_floor(
        model_id,
        pack_bytes,
        None,
        Some(lowram_floor),
        1_433 * MIB,
    );
    assert_eq!(tiny_1_4g.verdict, FitnessVerdict::Oom);
    assert!(!tiny_1_4g.can_load());

    let tiny_512m = evaluate_model_fitness_with_resident_floor(
        model_id,
        pack_bytes,
        None,
        Some(lowram_floor),
        512 * MIB,
    );
    assert_eq!(tiny_512m.verdict, FitnessVerdict::Oom);
    assert!(!tiny_512m.can_load());
}
