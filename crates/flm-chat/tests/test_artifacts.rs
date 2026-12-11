// verification-level: V5
//! Unit tests for rich artifacts taxonomy, versioned store, diffing, and envelope parsing.
#![cfg(test)]

use std::{error::Error, str::FromStr};

use flm_chat::{
    ArtifactDiff, ArtifactKind, ArtifactRecord, ArtifactStore, ConversationId, ConversationTree,
    DiffKind, PresetId, parse_artifact_envelopes,
};

#[test]
fn test_artifact_kind_properties_and_parsing() -> Result<(), Box<dyn Error>> {
    let kinds = [
        ArtifactKind::Document,
        ArtifactKind::DataSheet,
        ArtifactKind::VisualDiagram,
        ArtifactKind::StudyDeck,
        ArtifactKind::InteractiveWebApp,
        ArtifactKind::CodeSnippet,
    ];

    assert_eq!(kinds.len(), 6);

    for kind in kinds {
        let json = serde_json::to_string(&kind)?;
        let parsed: ArtifactKind = serde_json::from_str(&json)?;
        assert_eq!(parsed, kind);
        assert_ne!(kind.as_str(), "");
        assert_ne!(kind.display_name(), "");
        assert_ne!(kind.file_extension(), "");
        assert_ne!(kind.mime_type(), "");
        assert_ne!(kind.icon_name(), "");
    }

    assert_eq!(ArtifactKind::from_str("document")?, ArtifactKind::Document);
    assert_eq!(
        ArtifactKind::from_str("data_sheet")?,
        ArtifactKind::DataSheet
    );
    assert_eq!(
        ArtifactKind::from_str("visual_diagram")?,
        ArtifactKind::VisualDiagram
    );
    assert_eq!(
        ArtifactKind::from_str("study_deck")?,
        ArtifactKind::StudyDeck
    );
    assert_eq!(
        ArtifactKind::from_str("interactive_web_app")?,
        ArtifactKind::InteractiveWebApp
    );
    assert_eq!(
        ArtifactKind::from_str("code_snippet")?,
        ArtifactKind::CodeSnippet
    );

    assert_eq!(
        ArtifactKind::parse_flexible("doc"),
        Some(ArtifactKind::Document)
    );
    assert_eq!(
        ArtifactKind::parse_flexible("spreadsheet"),
        Some(ArtifactKind::DataSheet)
    );
    assert_eq!(
        ArtifactKind::parse_flexible("mermaid"),
        Some(ArtifactKind::VisualDiagram)
    );
    assert_eq!(
        ArtifactKind::parse_flexible("flashcards"),
        Some(ArtifactKind::StudyDeck)
    );
    assert_eq!(
        ArtifactKind::parse_flexible("webapp"),
        Some(ArtifactKind::InteractiveWebApp)
    );
    assert_eq!(
        ArtifactKind::parse_flexible("script"),
        Some(ArtifactKind::CodeSnippet)
    );
    assert_eq!(
        ArtifactKind::parse_flexible("nonexistent_unknown_kind"),
        None
    );

    Ok(())
}

#[test]
fn test_artifact_record_version_lifecycle_and_scrubbing() -> Result<(), Box<dyn Error>> {
    let mut record = ArtifactRecord::new(
        "tokyo-itinerary",
        ArtifactKind::Document,
        "Tokyo 5-Day Trip",
        "# Tokyo Day 1\nArrive in Shinjuku.",
        1_700_000_000_000,
    );

    assert_eq!(record.id, "tokyo-itinerary");
    assert_eq!(record.kind, ArtifactKind::Document);
    assert_eq!(record.title, "Tokyo 5-Day Trip");
    assert_eq!(record.current_version, 1);
    assert_eq!(record.version_count(), 1);
    assert_eq!(
        record.current_content(),
        "# Tokyo Day 1\nArrive in Shinjuku."
    );
    assert_eq!(
        record.latest_content(),
        "# Tokyo Day 1\nArrive in Shinjuku."
    );

    let v2_num = record.add_version(
        "# Tokyo Day 1\nArrive in Shinjuku.\n# Tokyo Day 2\nVisit Shibuya & Harajuku.",
        1_700_000_010_000,
    );
    assert_eq!(v2_num, 2);
    assert_eq!(record.current_version, 2);
    assert_eq!(record.version_count(), 2);
    assert!(record.current_content().contains("Shibuya"));

    let v3_num = record.add_version(
        "# Tokyo Day 1\nArrive in Shinjuku.\n# Tokyo Day 2\nVisit Shibuya & Harajuku.\n# Tokyo Day 3\nDay trip to Kyoto.",
        1_700_000_020_000,
    );
    assert_eq!(v3_num, 3);
    assert_eq!(record.current_version, 3);
    assert_eq!(record.version_count(), 3);

    // Scrub back to v1
    record.scrub_to_version(1)?;
    assert_eq!(record.current_version, 1);
    assert_eq!(
        record.current_content(),
        "# Tokyo Day 1\nArrive in Shinjuku."
    );
    assert!(record.latest_content().contains("Kyoto"));

    // Scrub to v2
    record.scrub_to_version(2)?;
    assert_eq!(record.current_version, 2);
    assert!(record.current_content().contains("Shibuya"));
    assert!(!record.current_content().contains("Kyoto"));

    // Invalid scrub out of bounds
    assert!(record.scrub_to_version(0).is_err());
    assert!(record.scrub_to_version(99).is_err());

    Ok(())
}

#[test]
fn test_artifact_diff_computation_and_unified_format() {
    let old_text = "Line 1: Introduction\nLine 2: Overview\nLine 3: Details\nLine 4: Conclusion";
    let new_text = "Line 1: Introduction\nLine 2: Expanded Overview\nLine 3: Details\nLine 3.5: Added Note\nLine 4: Conclusion";

    let diff = ArtifactDiff::compute(old_text, new_text, 1, 2);
    assert_eq!(diff.old_version, 1);
    assert_eq!(diff.new_version, 2);
    assert_eq!(diff.deletions_count, 1);
    assert_eq!(diff.additions_count, 2);
    assert_ne!(diff.hunks.len(), 0);

    let mut found_deleted = false;
    let mut found_added_overview = false;
    let mut found_added_note = false;

    for line in &diff.lines {
        if line.kind == DiffKind::Deletion && line.content == "Line 2: Overview" {
            found_deleted = true;
            assert_eq!(line.old_line_number, Some(2));
            assert_eq!(line.new_line_number, None);
        }
        if line.kind == DiffKind::Addition && line.content == "Line 2: Expanded Overview" {
            found_added_overview = true;
            assert_eq!(line.old_line_number, None);
            assert_eq!(line.new_line_number, Some(2));
        }
        if line.kind == DiffKind::Addition && line.content == "Line 3.5: Added Note" {
            found_added_note = true;
            assert_eq!(line.old_line_number, None);
            assert_eq!(line.new_line_number, Some(4));
        }
    }

    assert!(found_deleted);
    assert!(found_added_overview);
    assert!(found_added_note);

    let unified = diff.to_unified_diff();
    assert!(unified.starts_with("--- v1\n+++ v2\n"));
    assert!(unified.contains("-Line 2: Overview"));
    assert!(unified.contains("+Line 2: Expanded Overview"));
    assert!(unified.contains("+Line 3.5: Added Note"));
}

#[test]
fn test_artifact_diff_identical_and_empty() {
    let same_text = "Alpha\nBeta\nGamma";
    let diff = ArtifactDiff::compute(same_text, same_text, 1, 2);
    assert_eq!(diff.additions_count, 0);
    assert_eq!(diff.deletions_count, 0);
    assert_eq!(diff.hunks.len(), 0);

    let empty_diff = ArtifactDiff::compute("", "", 1, 2);
    assert_eq!(empty_diff.additions_count, 0);
    assert_eq!(empty_diff.deletions_count, 0);
    assert_eq!(empty_diff.lines.len(), 0);
}

#[test]
fn test_parse_artifact_envelopes_xml() {
    let message = r#"
Here is the travel itinerary you requested:

<flm-artifact id="tokyo-trip" kind="document" title="Tokyo Itinerary">
# Tokyo Itinerary
- Day 1: Asakusa
- Day 2: Shibuya
</flm-artifact>

And here is the budget breakdown:

<flm-artifact id="budget-sheet" kind="data_sheet" title="Trip Budget">
Category,Amount,Currency
Hotel,800,USD
Food,400,USD
Transit,150,USD
</flm-artifact>

Let me know if you want changes!
"#;

    let parsed = parse_artifact_envelopes(message);
    assert_eq!(parsed.len(), 2);

    let doc = &parsed[0];
    assert_eq!(doc.id, "tokyo-trip");
    assert_eq!(doc.kind, ArtifactKind::Document);
    assert_eq!(doc.title, "Tokyo Itinerary");
    assert!(doc.content.contains("# Tokyo Itinerary"));

    let sheet = &parsed[1];
    assert_eq!(sheet.id, "budget-sheet");
    assert_eq!(sheet.kind, ArtifactKind::DataSheet);
    assert_eq!(sheet.title, "Trip Budget");
    assert!(sheet.content.contains("Category,Amount,Currency"));
}

#[test]
fn test_parse_artifact_envelopes_unclosed_streaming() {
    let partial_message = r#"
<flm-artifact id="stream-app" kind="interactive_web_app" title="Live Calculator">
<!DOCTYPE html>
<html>
<body>
<h1>Calculator</h1>
</body>
</html>
"#;

    let parsed = parse_artifact_envelopes(partial_message);
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].id, "stream-app");
    assert_eq!(parsed[0].kind, ArtifactKind::InteractiveWebApp);
    assert_eq!(parsed[0].title, "Live Calculator");
    assert!(parsed[0].content.contains("<h1>Calculator</h1>"));
}

#[test]
fn test_artifact_store_crud_and_tree_integration() -> Result<(), Box<dyn Error>> {
    let mut store = ArtifactStore::new();
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);

    store.upsert_version(
        "deck-1",
        ArtifactKind::StudyDeck,
        "Rust Fundamentals",
        r#"[{"front": "What is borrow checker?", "back": "Enforces lifetime safety."}]"#,
        1_000,
    );

    assert_eq!(store.len(), 1);
    assert!(!store.is_empty());

    let deck = store.get("deck-1").ok_or("deck-1 missing")?;
    assert_eq!(deck.current_version, 1);

    store.upsert_version(
        "deck-1",
        ArtifactKind::StudyDeck,
        "Rust Fundamentals v2",
        r#"[{"front": "What is borrow checker?", "back": "Enforces lifetime safety."}, {"front": "What is Send?", "back": "Transfer across threads."}]"#,
        2_000,
    );

    let deck_v2 = store.get("deck-1").ok_or("deck-1 missing")?;
    assert_eq!(deck_v2.current_version, 2);
    assert_eq!(deck_v2.title, "Rust Fundamentals v2");

    let diff = store.diff("deck-1", 1, 2)?;
    assert_eq!(diff.additions_count, 1);

    store.scrub_version("deck-1", 1)?;
    let deck_scrubbed = store.get("deck-1").ok_or("deck-1 missing")?;
    assert_eq!(deck_scrubbed.current_version, 1);

    let list = store.list();
    assert_eq!(list.len(), 1);

    // Test integration with ConversationTree
    let mut tree = ConversationTree::new(
        ConversationId::new("conv_artifact_test"),
        PresetId::new("assistant"),
    );

    let v1 = tree.record_artifact(
        "doc-diag",
        ArtifactKind::VisualDiagram,
        "System Arch",
        "graph TD;\nA-->B;\nB-->C;",
        5_000,
    );
    assert_eq!(v1, 1);

    let art = tree.get_artifact("doc-diag").ok_or("doc-diag missing")?;
    assert_eq!(art.kind, ArtifactKind::VisualDiagram);
    assert_eq!(tree.list_artifacts().len(), 1);

    tree.scrub_artifact_version("doc-diag", 1)?;

    Ok(())
}
