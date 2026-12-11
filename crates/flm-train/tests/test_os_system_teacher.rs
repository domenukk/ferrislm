// verification-level: V5
//! End-to-end integration tests for [`flm_train::os_system_teacher`] (`iOS FoundationModels`,
//! `Android AICore / Gemini Nano`, `macOS`, `Web`).
#![cfg(test)]

use flm_train::{
    OsLocalModelRuntimeKind, OsModelAvailability, OsModelUnavailableReason, OsSystemTeacherTrainer,
    OsTeacherCompletion, OsTeacherDistilStrategy, OsTeacherError, OsTeacherPromptItem,
    SharedOsLocalModelBridge, TinyCpuTrainer, TinyTrainConfig, build_os_teacher_judge_request,
    parse_os_teacher_judge_verdict,
    trajectory_curator::{EnsembleSplitBranchRecord, EnsembleSplitTurnGroup, PostTrainMode},
};

fn deterministic_tokenize(text: &str) -> Vec<u32> {
    text.split_whitespace()
        .enumerate()
        .map(|(idx, word)| {
            let mut h = (match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            })
            .wrapping_add(3);
            for b in word.bytes() {
                h = h.wrapping_mul(31).wrapping_add(u32::from(b));
            }
            (h % 28) + 2
        })
        .collect()
}

fn make_tiny_trainer(seed: u64) -> TinyCpuTrainer {
    let cfg = TinyTrainConfig::new(2, 64, 128, 32, 4, 2.0);
    TinyCpuTrainer::new_seeded(cfg, seed)
}

#[test]
fn test_os_runtime_zero_app_ram_and_loud_logit_refusal() {
    for kind in [
        OsLocalModelRuntimeKind::IosFoundationModels,
        OsLocalModelRuntimeKind::MacosFoundationModels,
        OsLocalModelRuntimeKind::AndroidAiCoreGeminiNano,
        OsLocalModelRuntimeKind::WebBuiltInPromptApi,
    ] {
        assert_eq!(
            kind.app_process_ram_overhead_bytes(),
            0,
            "out-of-process OS runtime {kind:?} must add 0 B to app jetsam/lmkd footprint"
        );
        assert!(
            !kind.supports_raw_logits(),
            "OS black-box runtime {kind:?} must not claim raw logit support"
        );
        let err = OsSystemTeacherTrainer::verify_raw_logits_supported(kind)
            .expect_err("logit distillation must be refused loudly on OS text/schema APIs");
        assert!(matches!(
            err,
            OsTeacherError::RawLogitsUnsupportedByOsRuntime(_)
        ));
    }
}

#[test]
fn test_unavailable_os_bridge_fails_loudly_without_silent_fallback() {
    let bridge =
        SharedOsLocalModelBridge::new_isolated(OsLocalModelRuntimeKind::IosFoundationModels);
    bridge.set_availability(OsModelAvailability::Unavailable {
        runtime_kind: OsLocalModelRuntimeKind::IosFoundationModels,
        reason: OsModelUnavailableReason::SystemSettingDisabled,
        detail: "Apple Intelligence is disabled in Settings".to_owned(),
    });

    let mut trainer = make_tiny_trainer(77);
    let orchestrator = OsSystemTeacherTrainer::new(
        OsTeacherDistilStrategy::SequenceSft,
        4,
        0.10,
        64 * 1024 * 1024,
        None,
    );
    let prompts = vec![OsTeacherPromptItem {
        prompt_id: "p1".to_owned(),
        system_instructions: None,
        user_prompt: "Explain Rust ownership rules concisely.".to_owned(),
        prompt_tokens: vec![2, 5, 8, 11],
        student_completion_text: None,
        student_completion_tokens: Vec::new(),
    }];

    let err = orchestrator
        .run_training(
            &bridge,
            &mut trainer,
            &prompts,
            &[],
            &deterministic_tokenize,
        )
        .expect_err("unavailable OS runtime must fail loudly");
    assert_eq!(
        err,
        OsTeacherError::RuntimeUnavailable {
            runtime_kind: "ios_foundation_models".to_owned(),
            reason: "system_setting_disabled".to_owned(),
            detail: "Apple Intelligence is disabled in Settings".to_owned(),
        }
    );
}

#[test]
fn test_ios_foundation_models_and_android_aicore_sequence_sft_convergence() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    for (runtime_kind, model_id) in [
        (
            OsLocalModelRuntimeKind::IosFoundationModels,
            "apple.foundation-models.system-default",
        ),
        (
            OsLocalModelRuntimeKind::AndroidAiCoreGeminiNano,
            "google.android-aicore.gemini-nano",
        ),
    ] {
        let bridge = SharedOsLocalModelBridge::new_isolated(runtime_kind);
        bridge.set_availability(OsModelAvailability::Available {
            runtime_kind,
            model_id: model_id.to_owned(),
            max_context_tokens: 4096,
            supports_guided_json: runtime_kind == OsLocalModelRuntimeKind::IosFoundationModels,
        });
        bridge.submit_completion(OsTeacherCompletion {
            prompt_id: "rust_borrow_q1".to_owned(),
            completion_text:
                "Each value in Rust has a single owner and references cannot outlive the owner."
                    .to_owned(),
            runtime_kind,
            model_id: model_id.to_owned(),
        });

        let mut trainer = make_tiny_trainer(42);
        let export_subdir = temp_dir.path().join(runtime_kind.as_str());
        let orchestrator = OsSystemTeacherTrainer::new(
            OsTeacherDistilStrategy::SequenceSft,
            8,
            0.12,
            64 * 1024 * 1024,
            Some(export_subdir),
        );
        let prompts = vec![OsTeacherPromptItem {
            prompt_id: "rust_borrow_q1".to_owned(),
            system_instructions: Some("Answer accurately in one sentence.".to_owned()),
            user_prompt: "How does ownership work in Rust?".to_owned(),
            prompt_tokens: vec![3, 7, 11, 15, 19],
            student_completion_text: None,
            student_completion_tokens: Vec::new(),
        }];

        let receipt = orchestrator
            .run_training(
                &bridge,
                &mut trainer,
                &prompts,
                &[],
                &deterministic_tokenize,
            )
            .expect("SFT distillation from OS local model should succeed");

        assert_eq!(receipt.runtime_kind, runtime_kind);
        assert_eq!(receipt.resource_plan.teacher_app_ram_bytes, 0);
        assert!(
            receipt.final_loss < receipt.initial_loss,
            "expected SFT loss to decrease for {:?}: initial={} final={}",
            runtime_kind,
            receipt.initial_loss,
            receipt.final_loss
        );

        let audit = receipt
            .prompt_leakage_audit
            .expect("SequenceSft must produce PromptGradientLeakageAudit");
        assert!(audit.max_prompt_or_stdout_logit_grad_abs.abs() < f32::EPSILON);
        assert!(audit.prompt_only_adapter_grad_norm.abs() < f32::EPSILON);
        assert!(audit.mutated_prompt_target_loss_diff.abs() < f32::EPSILON);
        assert!(audit.supervised_adapter_grad_norm > 0.0);

        let jsonl_path = receipt
            .exported_sft_jsonl_path
            .expect("SFT JSONL should be exported");
        assert!(jsonl_path.is_file());
    }
}

#[test]
fn test_teacher_vs_student_orpo_and_dpo_preference_alignment() {
    for mode in [PostTrainMode::Orpo, PostTrainMode::Dpo] {
        let bridge =
            SharedOsLocalModelBridge::new_isolated(OsLocalModelRuntimeKind::IosFoundationModels);
        bridge.set_availability(OsModelAvailability::Available {
            runtime_kind: OsLocalModelRuntimeKind::IosFoundationModels,
            model_id: "apple.foundation-models.system-default".to_owned(),
            max_context_tokens: 4096,
            supports_guided_json: true,
        });
        bridge.submit_completion(OsTeacherCompletion {
            prompt_id: "pref_1".to_owned(),
            completion_text: "Use checked_mul to prevent integer overflow on shape dimensions."
                .to_owned(),
            runtime_kind: OsLocalModelRuntimeKind::IosFoundationModels,
            model_id: "apple.foundation-models.system-default".to_owned(),
        });

        let mut trainer = make_tiny_trainer(101);
        let orchestrator = OsSystemTeacherTrainer::new(
            OsTeacherDistilStrategy::TeacherVsStudentPreference(mode),
            8,
            0.08,
            64 * 1024 * 1024,
            None,
        );
        let prompts = vec![OsTeacherPromptItem {
            prompt_id: "pref_1".to_owned(),
            system_instructions: None,
            user_prompt: "How should we compute tensor byte sizes safely?".to_owned(),
            prompt_tokens: vec![4, 8, 12, 16],
            student_completion_text: Some("Multiply dimensions directly with *".to_owned()),
            student_completion_tokens: vec![21, 22, 23, 24],
        }];

        let receipt = orchestrator
            .run_training(
                &bridge,
                &mut trainer,
                &prompts,
                &[],
                &deterministic_tokenize,
            )
            .expect("TeacherVsStudentPreference should converge");

        let report = receipt
            .preference_report
            .expect("preference_report must be populated");
        assert!(
            report.final_log_odds_margin > report.initial_log_odds_margin,
            "expected {:?} preference margin to increase: initial={} final={}",
            mode,
            report.initial_log_odds_margin,
            report.final_log_odds_margin
        );
        assert!(report.prompt_grad_leakage_max_abs.abs() < f32::EPSILON);
    }
}

#[test]
fn test_judge_multi_branch_candidates_across_ios_and_android_formats() {
    let group = EnsembleSplitTurnGroup {
        group_id: "split_42".to_owned(),
        prompt_text: "Write a bounds-checked slice helper in Rust.".to_owned(),
        prompt_tokens: vec![2, 6, 10, 14],
        branches: vec![
            EnsembleSplitBranchRecord {
                branch_index: 0,
                role_label: "StudentBranchA".to_owned(),
                completion_text: "unsafe { slice.get_unchecked(idx) }".to_owned(),
                completion_tokens: vec![19, 20, 21, 22],
                selected_as_winner: false,
                tool_exit_code: None,
            },
            EnsembleSplitBranchRecord {
                branch_index: 1,
                role_label: "StudentBranchB".to_owned(),
                completion_text: "slice.get(idx).ok_or(BoundsError::OutOfRange(idx))".to_owned(),
                completion_tokens: vec![7, 9, 13, 17],
                selected_as_winner: false,
                tool_exit_code: Some(0),
            },
        ],
        is_user_regeneration: false,
    };

    let judge_req = build_os_teacher_judge_request(&group);
    assert_eq!(judge_req.prompt_id, "judge:split_42");
    assert!(judge_req.response_json_schema.is_some());

    // Verify markdown-fenced JSON parsing (e.g. Android AICore text completion)
    let fenced_json = "```json\n{\"winner_branch_index\":1,\"loser_branch_index\":0,\"winner_score\":9.5,\"loser_score\":1.0,\"reason\":\"Branch 1 uses safe bounds checking while Branch 0 uses unsafe.\"}\n```";
    let parsed = parse_os_teacher_judge_verdict(&group, fenced_json)
        .expect("markdown-fenced judge JSON should parse cleanly");
    assert_eq!(parsed.winner_branch_index, 1);
    assert_eq!(parsed.loser_branch_index, 0);

    let bridge =
        SharedOsLocalModelBridge::new_isolated(OsLocalModelRuntimeKind::AndroidAiCoreGeminiNano);
    bridge.set_availability(OsModelAvailability::Available {
        runtime_kind: OsLocalModelRuntimeKind::AndroidAiCoreGeminiNano,
        model_id: "google.android-aicore.gemini-nano".to_owned(),
        max_context_tokens: 4096,
        supports_guided_json: false,
    });
    bridge.submit_completion(OsTeacherCompletion {
        prompt_id: judge_req.prompt_id,
        completion_text: fenced_json.to_owned(),
        runtime_kind: OsLocalModelRuntimeKind::AndroidAiCoreGeminiNano,
        model_id: "google.android-aicore.gemini-nano".to_owned(),
    });

    let mut trainer = make_tiny_trainer(202);
    let orchestrator = OsSystemTeacherTrainer::new(
        OsTeacherDistilStrategy::JudgeMultiBranchCandidates(PostTrainMode::Orpo),
        6,
        0.08,
        64 * 1024 * 1024,
        None,
    );
    let receipt = orchestrator
        .run_training(
            &bridge,
            &mut trainer,
            &[],
            std::slice::from_ref(&group),
            &deterministic_tokenize,
        )
        .expect("JudgeMultiBranchCandidates training should succeed");

    let report = receipt
        .preference_report
        .expect("preference_report must be present");
    assert!(report.final_log_odds_margin > report.initial_log_odds_margin);
    assert!(report.prompt_grad_leakage_max_abs.abs() < f32::EPSILON);
}

#[test]
fn test_l166_b1_shared_os_local_model_bridge_correlated_streaming_and_failure() {
    use std::sync::Arc;

    use flm_train::OsTeacherGenerateRequest;

    let bridge =
        SharedOsLocalModelBridge::new_isolated(OsLocalModelRuntimeKind::WebBuiltInPromptApi);
    bridge.set_availability(OsModelAvailability::Available {
        runtime_kind: OsLocalModelRuntimeKind::WebBuiltInPromptApi,
        model_id: "window.ai.languageModel".to_owned(),
        max_context_tokens: 4096,
        supports_guided_json: false,
    });

    let bridge_cb = bridge.clone();
    bridge.set_request_dispatch_handler(Some(Arc::new(move |req: &OsTeacherGenerateRequest| {
        if req.prompt_id == "fail_prompt" {
            return Err("window.ai session quota exceeded".to_owned());
        }
        let pid = req.prompt_id.clone();
        assert!(
            bridge_cb
                .pending_requests()
                .iter()
                .any(|p| p.prompt_id == pid)
        );
        let b_inner = bridge_cb.clone();
        std::thread::spawn(move || {
            b_inner
                .push_streaming_delta(&pid, "Streaming ")
                .expect("push delta 1");
            b_inner
                .push_streaming_delta(&pid, "distillation ")
                .expect("push delta 2");
            b_inner
                .complete_streaming_request(
                    &pid,
                    Some("Streaming distillation from window.ai teacher"),
                )
                .expect("complete streaming request");
        });
        Ok(())
    })));

    let mut trainer = make_tiny_trainer(303);
    let orchestrator = OsSystemTeacherTrainer::new(
        OsTeacherDistilStrategy::SequenceSft,
        6,
        0.10,
        64 * 1024 * 1024,
        None,
    );
    let prompts = vec![OsTeacherPromptItem {
        prompt_id: "web_stream_1".to_owned(),
        system_instructions: Some("Stream concise explanation.".to_owned()),
        user_prompt: "How does browser built-in AI distillation work?".to_owned(),
        prompt_tokens: vec![2, 5, 9, 13],
        student_completion_text: None,
        student_completion_tokens: Vec::new(),
    }];

    let receipt = orchestrator
        .run_training(
            &bridge,
            &mut trainer,
            &prompts,
            &[],
            &deterministic_tokenize,
        )
        .expect("streaming SFT from SharedOsLocalModelBridge should succeed");
    assert_eq!(
        receipt.runtime_kind,
        OsLocalModelRuntimeKind::WebBuiltInPromptApi
    );
    assert!(receipt.final_loss < receipt.initial_loss);

    let fail_prompts = vec![OsTeacherPromptItem {
        prompt_id: "fail_prompt".to_owned(),
        system_instructions: None,
        user_prompt: "Trigger failure".to_owned(),
        prompt_tokens: vec![2, 4, 6, 8],
        student_completion_text: None,
        student_completion_tokens: Vec::new(),
    }];
    let err = orchestrator
        .run_training(
            &bridge,
            &mut trainer,
            &fail_prompts,
            &[],
            &deterministic_tokenize,
        )
        .expect_err("failed streaming dispatch must return OsTeacherError::GenerationFailed");
    assert!(matches!(
        err,
        OsTeacherError::GenerationFailed { prompt_id, message }
            if prompt_id == "fail_prompt" && message.contains("window.ai session quota exceeded")
    ));
}
