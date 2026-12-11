// verification-level: V5
//! Integration tests for `L119.B.1`: Unified `ParamFilterMode`, MoE Router Gate `LoraDelta` (`gate.weight`),
//! Sparse Active-Expert Paged `LoRA` `(A_e, B_e)`, and `O(1 layer)` `LOMO` memory budget enforcement
//! (`docs/design/training_and_quant.md` §1.3, §9.1, §9.5).
#![cfg(test)]

use std::str::FromStr;

use flm_model::LoraDelta;
use flm_train::{LoraTargetKind, ParamFilterMode, StreamedMoeTrainer};

const TEST_NUM_LAYERS: usize = 2;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_TOP_K: usize = 2;
const TEST_VOCAB_SIZE: usize = 64;
const TEST_LORA_RANK: usize = 4;
const TEST_LORA_SCALE: f32 = 4.0;
const TEST_LEARNING_RATE: f32 = 0.02;
const TEST_SEED: u64 = 0x119B_0001;
const FINITE_DIFF_EPS: f32 = 2.0e-3;
const MAX_FINITE_DIFF_REL_ERR: f32 = 3.0e-3;

#[test]
fn test_param_filter_mode_predicate_and_cli_roundtrip() {
    for mode in ParamFilterMode::ALL {
        let flag = mode.as_cli_flag();
        let parsed = ParamFilterMode::from_cli_flag(flag);
        assert_eq!(parsed, Some(mode));
        let from_str = ParamFilterMode::from_str(flag);
        assert_eq!(from_str, Ok(mode));
        assert_eq!(mode.to_string(), flag);
    }

    let attn_lora = "model.layers.0.self_attn.q_proj.lora_A.weight";
    let shared_exp_lora = "model.layers.0.mlp.shared_experts.up_proj.lora_B.weight";
    let router_gate_lora = "model.layers.0.mlp.gate.weight.lora_A.weight";
    let active_exp_lora = "model.layers.0.mlp.experts.2.down_proj.lora_A.weight";
    let inactive_exp_lora = "model.layers.0.mlp.experts.5.down_proj.lora_A.weight";
    let layer0_weight = "model.layers.0.self_attn.q_proj.weight";
    let layer1_weight = "model.layers.1.self_attn.q_proj.weight";
    let tok_embd = "model.embed_tokens.weight";

    assert_eq!(
        LoraDelta::classify_target(router_gate_lora),
        LoraTargetKind::RouterGate
    );
    assert_eq!(
        LoraDelta::classify_target(active_exp_lora),
        LoraTargetKind::RoutedExpert {
            expert_id: 2,
            proj_name: "down_proj".to_owned(),
        }
    );

    let active_experts = [2_usize, 6_usize];

    // 1. AttentionAndRouterLora
    let m_attn = ParamFilterMode::AttentionAndRouterLora;
    assert!(m_attn.requires_grad(attn_lora, None, &active_experts));
    assert!(m_attn.requires_grad(shared_exp_lora, None, &active_experts));
    assert!(m_attn.requires_grad(router_gate_lora, None, &active_experts));
    assert!(!m_attn.requires_grad(active_exp_lora, None, &active_experts));
    assert!(!m_attn.requires_grad(inactive_exp_lora, None, &active_experts));
    assert!(!m_attn.requires_grad(layer0_weight, None, &active_experts));
    assert!(!m_attn.requires_grad(tok_embd, None, &active_experts));

    // 2. SparseActiveExpertLora
    let m_sparse = ParamFilterMode::SparseActiveExpertLora;
    assert!(m_sparse.requires_grad(attn_lora, None, &active_experts));
    assert!(m_sparse.requires_grad(router_gate_lora, None, &active_experts));
    assert!(m_sparse.requires_grad(active_exp_lora, None, &active_experts));
    assert!(!m_sparse.requires_grad(inactive_exp_lora, None, &active_experts));
    assert!(!m_sparse.requires_grad(layer0_weight, None, &active_experts));

    // 3. LayerStreamedFullParam (LOMO reverse layer-by-layer)
    let m_lomo = ParamFilterMode::LayerStreamedFullParam;
    assert!(m_lomo.requires_grad(layer1_weight, Some(1), &active_experts));
    assert!(!m_lomo.requires_grad(layer0_weight, Some(1), &active_experts));
    assert!(!m_lomo.requires_grad(tok_embd, Some(1), &active_experts));
    assert!(!m_lomo.requires_grad(attn_lora, Some(1), &active_experts));

    // 4. AllParameters
    let m_all = ParamFilterMode::AllParameters;
    assert!(m_all.requires_grad(layer0_weight, None, &active_experts));
    assert!(m_all.requires_grad(layer1_weight, None, &active_experts));
    assert!(m_all.requires_grad(tok_embd, None, &active_experts));
}

#[test]
fn test_sparse_active_expert_moe_lora_and_router_gate_zero_inactive_mutation() {
    let mut trainer = StreamedMoeTrainer::new_seeded(
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        TEST_NUM_EXPERTS,
        TEST_TOP_K,
        TEST_VOCAB_SIZE,
        (TEST_LORA_RANK, TEST_LORA_SCALE),
        TEST_SEED,
    )
    .expect("construct StreamedMoeTrainer");

    let tokens = [3_u32, 7_u32];
    let targets = [11_u32, 19_u32];

    // Verify analytical gradient vs central finite difference on active expert and router gate LoRA
    let streamed_l0 = trainer
        .stream_layer_from_disk(0)
        .expect("stream layer 0 from SafeTensors");
    let active_e0 = trainer.moe_banks[0]
        .route_top_k(
            &streamed_l0.gate_w,
            &trainer.tok_embd[3 * TEST_HIDDEN_SIZE..4 * TEST_HIDDEN_SIZE],
            true,
        )
        .0[0];
    let mut probe_trainer = trainer.clone();
    let base_val = probe_trainer.moe_banks[0].expert_adapters[active_e0].lora_b[0];
    probe_trainer.moe_banks[0].expert_adapters[active_e0].lora_b[0] = base_val + FINITE_DIFF_EPS;
    let loss_plus =
        probe_trainer.forward_loss(&tokens, &targets, ParamFilterMode::SparseActiveExpertLora);
    probe_trainer.moe_banks[0].expert_adapters[active_e0].lora_b[0] = base_val - FINITE_DIFF_EPS;
    let loss_minus =
        probe_trainer.forward_loss(&tokens, &targets, ParamFilterMode::SparseActiveExpertLora);
    let num_grad = (loss_plus - loss_minus) / (2.0 * FINITE_DIFF_EPS);

    let mut step_probe = trainer.clone();
    let probe_report = step_probe
        .step_micro_batch(
            &tokens,
            &targets,
            ParamFilterMode::SparseActiveExpertLora,
            1.0,
        )
        .expect("step_probe executes");
    assert!(probe_report.loss.is_finite());
    let ana_grad = base_val - step_probe.moe_banks[0].expert_adapters[active_e0].lora_b[0];
    let denom = num_grad.abs().max(ana_grad.abs()).max(1.0e-5);
    let rel_err = (ana_grad - num_grad).abs() / denom;
    assert!(
        rel_err < MAX_FINITE_DIFF_REL_ERR,
        "active expert LoRA finite-difference mismatch: analytical={ana_grad}, numerical={num_grad}, rel_err={rel_err}"
    );

    // 1. Step under AttentionAndRouterLora: router gate mutates, ALL routed experts stay untouched
    let attn_router_report = trainer
        .step_micro_batch(
            &tokens,
            &targets,
            ParamFilterMode::AttentionAndRouterLora,
            TEST_LEARNING_RATE,
        )
        .expect("AttentionAndRouterLora step succeeds");
    assert!(
        attn_router_report.router_gate_grad_norm > 0.0,
        "MoE router gate.weight LoRA must receive non-zero gradient"
    );
    assert!(attn_router_report.active_expert_grad_norm.abs() < f32::EPSILON);
    assert!(attn_router_report.max_inactive_expert_grad.abs() < f32::EPSILON);
    assert!(attn_router_report.max_inactive_expert_param_delta.abs() < f32::EPSILON);

    // 2. Multi-step under SparseActiveExpertLora: active top-k experts mutate, inactive experts have exact 0.0 mutation
    let initial_loss =
        trainer.forward_loss(&tokens, &targets, ParamFilterMode::SparseActiveExpertLora);
    let mut final_loss = initial_loss;
    for _ in 0..6 {
        let report = trainer
            .step_micro_batch(
                &tokens,
                &targets,
                ParamFilterMode::SparseActiveExpertLora,
                TEST_LEARNING_RATE,
            )
            .expect("SparseActiveExpertLora step succeeds");
        assert!(report.router_gate_grad_norm > 0.0);
        assert!(report.active_expert_grad_norm > 0.0);
        assert!(
            report.max_inactive_expert_grad.abs() < f32::EPSILON,
            "inactive experts outside routed top-k must have exact 0.0 gradient"
        );
        assert!(
            report.max_inactive_expert_param_delta.abs() < f32::EPSILON,
            "inactive experts outside routed top-k must have exact 0.0 parameter delta"
        );
        assert!(
            report.observed_rss_bytes <= report.planned_host_bytes_peak,
            "observed RSS {} B exceeded planned_host_bytes_peak {} B",
            report.observed_rss_bytes,
            report.planned_host_bytes_peak
        );
        final_loss =
            trainer.forward_loss(&tokens, &targets, ParamFilterMode::SparseActiveExpertLora);
    }
    assert!(
        final_loss < initial_loss,
        "SparseActiveExpertLora must decrease cross-entropy loss: initial={initial_loss}, final={final_loss}"
    );
}

#[test]
fn test_layer_streamed_lomo_and_moe_lora_peak_rss_within_resource_plan() {
    let mut trainer = StreamedMoeTrainer::new_seeded(
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        TEST_NUM_EXPERTS,
        TEST_TOP_K,
        TEST_VOCAB_SIZE,
        (TEST_LORA_RANK, TEST_LORA_SCALE),
        TEST_SEED + 7,
    )
    .expect("construct StreamedMoeTrainer");

    let tokens = [2_u32, 5_u32, 9_u32, 12_u32];
    let targets = [4_u32, 8_u32, 13_u32, 15_u32];
    let emb_snapshot = trainer.tok_embd.clone();
    let head_snapshot = trainer.lm_head.clone();

    let initial_loss =
        trainer.forward_loss(&tokens, &targets, ParamFilterMode::LayerStreamedFullParam);
    let mut last_report = None;
    for _ in 0..6 {
        let report = trainer
            .step_micro_batch(
                &tokens,
                &targets,
                ParamFilterMode::LayerStreamedFullParam,
                TEST_LEARNING_RATE,
            )
            .expect("LayerStreamedFullParam LOMO step succeeds");
        assert!(
            report.working_set_bytes_peak
                <= trainer
                    .resource_plan
                    .breakdown
                    .trainable_param_and_grad_bytes,
            "LOMO working set {} B exceeded O(1 layer) budget {} B",
            report.working_set_bytes_peak,
            trainer
                .resource_plan
                .breakdown
                .trainable_param_and_grad_bytes
        );
        assert!(
            report.observed_rss_bytes <= report.planned_host_bytes_peak,
            "observed RSS {} B exceeded ResourcePlan::host_bytes_peak {} B",
            report.observed_rss_bytes,
            report.planned_host_bytes_peak
        );
        last_report = Some(report);
    }
    assert!(last_report.is_some());
    assert_eq!(
        trainer.tok_embd, emb_snapshot,
        "tok_embd must remain frozen under LayerStreamedFullParam"
    );
    assert_eq!(
        trainer.lm_head, head_snapshot,
        "lm_head must remain frozen under LayerStreamedFullParam"
    );
    let final_loss =
        trainer.forward_loss(&tokens, &targets, ParamFilterMode::LayerStreamedFullParam);
    assert!(
        final_loss < initial_loss,
        "LayerStreamedFullParam LOMO must reduce loss: initial={initial_loss}, final={final_loss}"
    );
}
