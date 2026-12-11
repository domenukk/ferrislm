// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L107.B.1`:
//! Verifies a 3-question `ask_question` call suspends the turn once, delivers all 3 `QuestionSpec`
//! items with `is_recommended` metadata, and returns the exact structured `UserQuestionAnswer`
//! (`selected_options`, `write_in_text`, `skipped`, `per_question_answers`) to the model.
#![cfg(test)]

use flm_agent::{AskQuestionTool, PerQuestionAnswer, Tool, UserQuestionAnswer, UserQuestionBroker};

#[tokio::test]
async fn test_three_question_stepper_suspends_once_and_preserves_full_answer_fidelity() {
    let broker = UserQuestionBroker::new();
    let tool = AskQuestionTool::new(broker.clone());
    let mut question_rx = broker.subscribe_questions();

    let broker_responder = broker.clone();
    let responder_handle = tokio::spawn(async move {
        let requested = question_rx
            .recv()
            .await
            .expect("must receive single UserQuestionRequested event for 3-question batch");

        assert_eq!(
            requested.questions.len(),
            3,
            "all 3 QuestionSpec items must be delivered in one suspension"
        );

        // Question 1: verify `(Recommended)` option sorting and badge metadata
        let q1 = &requested.questions[0];
        assert_eq!(q1.id, "storage_engine");
        assert_eq!(q1.header.as_deref(), Some("1. Storage Engine"));
        assert_eq!(q1.question, "Which trajectory store backend should we use?");
        assert!(!q1.allow_multiple);
        assert!(q1.allow_write_in);
        assert_eq!(q1.options.len(), 3);
        assert!(
            q1.options[0].is_recommended,
            "recommended option must be ordered first"
        );
        assert_eq!(q1.options[0].label, "Redb MVCC");
        assert_eq!(
            q1.options[0].description.as_deref(),
            Some("Zero-copy ACID B-tree with immediate durability")
        );

        // Question 2: multi-select checkboxes
        let q2 = &requested.questions[1];
        assert_eq!(q2.id, "target_platforms");
        assert_eq!(q2.header.as_deref(), Some("2. Platforms"));
        assert!(q2.allow_multiple);
        assert!(q2.options[0].is_recommended);
        assert_eq!(q2.options[0].label, "Android Vulkan");

        // Question 3: write-in customization
        let q3 = &requested.questions[2];
        assert_eq!(q3.id, "quant_scheme");
        assert_eq!(q3.header.as_deref(), Some("3. Quantization"));

        let structured_answer = UserQuestionAnswer {
            question_id: requested.question_id.clone(),
            selected_options: vec![
                "Redb MVCC".to_owned(),
                "Android Vulkan".to_owned(),
                "Linux Desktop".to_owned(),
                "Q4_0 Group-64".to_owned(),
            ],
            write_in_text: Some("Keep 16 KiB page alignment for Android 15+".to_owned()),
            skipped: false,
            per_question_answers: vec![
                PerQuestionAnswer {
                    id: "storage_engine".to_owned(),
                    selected_options: vec!["Redb MVCC".to_owned()],
                    write_in_text: None,
                    skipped: false,
                },
                PerQuestionAnswer {
                    id: "target_platforms".to_owned(),
                    selected_options: vec!["Android Vulkan".to_owned(), "Linux Desktop".to_owned()],
                    write_in_text: None,
                    skipped: false,
                },
                PerQuestionAnswer {
                    id: "quant_scheme".to_owned(),
                    selected_options: vec!["Q4_0 Group-64".to_owned()],
                    write_in_text: Some("Keep 16 KiB page alignment for Android 15+".to_owned()),
                    skipped: false,
                },
            ],
        };

        broker_responder
            .submit_answer(structured_answer)
            .expect("submit_answer must wake suspended turn");
    });

    let args = serde_json::json!({
        "questions": [
            {
                "id": "storage_engine",
                "header": "1. Storage Engine",
                "question": "Which trajectory store backend should we use?",
                "options": [
                    {
                        "label": "SQLite WAL",
                        "description": "Legacy relational store",
                        "is_recommended": false
                    },
                    {
                        "label": "Redb MVCC",
                        "description": "Zero-copy ACID B-tree with immediate durability",
                        "is_recommended": true
                    },
                    {
                        "label": "In-Memory",
                        "description": "Ephemeral test store",
                        "is_recommended": false
                    }
                ],
                "allow_multiple": false,
                "allow_write_in": true,
                "context_why": "Selecting durable storage layer for trajectories."
            },
            {
                "id": "target_platforms",
                "header": "2. Platforms",
                "question": "Which GPU targets should this build validate?",
                "options": [
                    "(Recommended) Android Vulkan",
                    "Linux Desktop",
                    "WebGPU Browser"
                ],
                "allow_multiple": true,
                "allow_write_in": true
            },
            {
                "id": "quant_scheme",
                "header": "3. Quantization",
                "question": "Which weight quantization layout should we target?",
                "options": [
                    {
                        "label": "Q4_0 Group-64",
                        "description": "4-bit affine group_size=64",
                        "is_recommended": true
                    },
                    {
                        "label": "Q8_0",
                        "description": "8-bit symmetric",
                        "is_recommended": false
                    }
                ],
                "allow_multiple": false,
                "allow_write_in": true
            }
        ]
    });

    let tool_output = tool
        .execute(&args)
        .await
        .expect("3-question ask_question call must resume and return structured answer");
    responder_handle
        .await
        .expect("responder task must complete cleanly");

    let decoded_answer: UserQuestionAnswer = serde_json::from_value(tool_output)
        .expect("tool output must deserialize into UserQuestionAnswer");

    assert!(!decoded_answer.skipped);
    assert_eq!(
        decoded_answer.selected_options,
        vec![
            "Redb MVCC",
            "Android Vulkan",
            "Linux Desktop",
            "Q4_0 Group-64"
        ]
    );
    assert_eq!(
        decoded_answer.write_in_text.as_deref(),
        Some("Keep 16 KiB page alignment for Android 15+")
    );
    assert_eq!(decoded_answer.per_question_answers.len(), 3);
    assert_eq!(decoded_answer.per_question_answers[0].id, "storage_engine");
    assert_eq!(
        decoded_answer.per_question_answers[1].selected_options,
        vec!["Android Vulkan", "Linux Desktop"]
    );
    assert_eq!(
        decoded_answer.per_question_answers[2]
            .write_in_text
            .as_deref(),
        Some("Keep 16 KiB page alignment for Android 15+")
    );
    assert!(
        decoded_answer
            .format_summary_chip()
            .starts_with("✓ Answered: Redb MVCC")
    );
}
