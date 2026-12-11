// verification-level: V5
//! Tests for change review
#![cfg(test)]
use flm_chat::{
    review::{
        ChangeReviewStatus, CommentState, FileChangeSet, ProposedFileChange, RevertTarget,
        ReviewComment, ReviewFeedback, ReviewVerdict, revert_change_set, update_comment_anchors,
    },
    types::{ApprovalId, RunId, TurnId},
};

#[test]
fn test_change_review() {
    let mut changes = FileChangeSet::default();

    let t1 = TurnId::new("t1");
    let r1 = RunId::new("r1");
    let a1 = ApprovalId::new("a1");

    let change = ProposedFileChange {
        change_id: "c1".to_owned(),
        turn_id: t1.clone(),
        run_id: r1.clone(),
        file_path: "src/main.rs".to_owned(),
        old_content: None,
        new_content: "fn main() {}".to_owned(),
        unified_diff: "+fn main() {}".to_owned(),
        status: ChangeReviewStatus::Approved {
            approval_id: a1.clone(),
        },
    };

    changes.insert(change);

    assert!(changes.by_turn_id.contains_key(&t1));
    assert!(changes.by_run_id.contains_key(&r1));
    assert!(changes.by_approval_id.contains_key(&a1));
    assert!(changes.by_change_id.contains_key("c1"));

    let revert_plan = revert_change_set(&changes, RevertTarget::WholeTurn { turn_id: t1 });
    assert_eq!(revert_plan.len(), 1);
    assert_eq!(revert_plan[0].old_content.as_deref(), Some("fn main() {}"));
    assert_eq!(revert_plan[0].new_content, "");

    let mut comments = vec![ReviewComment {
        comment_id: "com1".to_owned(),
        file_path: "src/main.rs".to_owned(),
        start_line: 1,
        end_line: 2,
        anchored_content_hash: "wrong_hash".to_owned(), // will transition to obsolete
        author: "user".to_owned(),
        body: "looks good".to_owned(),
        state: CommentState::Active,
    }];

    update_comment_anchors(&mut comments, "fn main() {\n}\n");
    assert_eq!(comments[0].state, CommentState::Obsolete);

    let feedback = ReviewFeedback {
        verdict: ReviewVerdict::RequestChanges,
        summary: "Fix issues".to_owned(),
        comments: vec![ReviewComment {
            comment_id: "com2".to_owned(),
            file_path: "src/main.rs".to_owned(),
            start_line: 1,
            end_line: 1,
            anchored_content_hash: "hash".to_owned(),
            author: "user".to_owned(),
            body: "change this line".to_owned(),
            state: CommentState::Active,
        }],
    };

    let block = feedback.to_tainted_prompt_block();
    assert!(block.contains("<review_feedback taint=\"user_review\">"));
    assert!(block.contains("Verdict: RequestChanges"));
    assert!(block.contains("change this line"));
}
