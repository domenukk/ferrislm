// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L114.A.1`: Tokenizer-measured `ContextLedger`, `ContextCapacity`,
//! `ContextZone`, and `ContextZoneUsage`.
#![cfg(test)]

use flm_common::{
    ContextCapacity, ContextCapacityUnavailable, ContextLedger, ContextZone, TokenCount,
    resolve_context_capacity,
};

/// Deterministic whitespace + punctuation word-piece reference counter simulating
/// `tokenizer.encode(zone_text).len()` on a known vocabulary fixture.
fn reference_encode_tokens(text: &str) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut ids = Vec::new();
    for (idx, part) in text.split_whitespace().enumerate() {
        let base = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
        ids.push(base);
        if part.len() > 6 {
            ids.push(base.saturating_add(1000));
        }
    }
    ids
}

#[test]
fn test_context_ledger_per_zone_counts_equal_tokenizer_encode_len() {
    let system_text = "You are ferrisLM. Give clear, accurate answers.";
    let tools_text = r#"{"name":"fs_read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}"#;
    let skills_text = "skill: workspace-automation — automate sandbox filesystem tasks";
    let workspace_text = "root: /workspace (writable) memory: user prefers concise Rust code";
    let conversation_text =
        "User: Explain ContextLedger SSOT.\nAssistant: Every count comes from tokenizer.encode.";

    let zone_inputs: &[(ContextZone, &str)] = &[
        (ContextZone::SystemPrompt, system_text),
        (ContextZone::ToolSchemas, tools_text),
        (ContextZone::SkillCatalog, skills_text),
        (ContextZone::WorkspaceAndMemories, workspace_text),
        (ContextZone::Conversation, conversation_text),
    ];

    let attachment_spans = [TokenCount::new(102), TokenCount::new(402)];
    let capacity = resolve_context_capacity(32_768);
    assert_eq!(capacity, ContextCapacity::Known(TokenCount::new(32_768)));

    let ledger_res: Result<ContextLedger, std::convert::Infallible> =
        ContextLedger::measure(capacity, zone_inputs, &attachment_spans, |zone_text| {
            let encoded = reference_encode_tokens(zone_text);
            let count = u32::try_from(encoded.len()).unwrap_or(0);
            Ok(TokenCount::new(count))
        });
    assert!(ledger_res.is_ok());
    let ledger = match ledger_res {
        Ok(l) => l,
        Err(never) => match never {},
    };

    let mut expected_total = 0_u32;
    for &(zone, text) in zone_inputs {
        let expected_zone_len =
            u32::try_from(reference_encode_tokens(text).len()).expect("zone length fits in u32");
        let actual_zone_len = ledger.zone_tokens(zone).get();
        assert_eq!(
            actual_zone_len, expected_zone_len,
            "zone {zone} token count must equal tokenizer.encode(zone_text).len()"
        );
        expected_total = expected_total.saturating_add(expected_zone_len);
    }

    let expected_attachments = 102_u32 + 402_u32;
    assert_eq!(
        ledger.zone_tokens(ContextZone::Attachments),
        TokenCount::new(expected_attachments)
    );
    expected_total = expected_total.saturating_add(expected_attachments);

    assert_eq!(ledger.used(), TokenCount::new(expected_total));
    assert_eq!(ledger.used, TokenCount::new(expected_total));
}

#[test]
fn test_context_ledger_empty_conversation_and_unclamped_overflow() {
    let capacity = ContextCapacity::Known(TokenCount::new(100));
    let zone_inputs: &[(ContextZone, &str)] = &[
        (ContextZone::SystemPrompt, "system rules"),
        (ContextZone::Conversation, ""),
    ];
    let ledger_res: Result<ContextLedger, std::convert::Infallible> =
        ContextLedger::measure(capacity, zone_inputs, &[TokenCount::new(150)], |text| {
            let count = u32::try_from(reference_encode_tokens(text).len())
                .expect("token count fits in u32");
            Ok(TokenCount::new(count))
        });
    assert!(ledger_res.is_ok());
    let ledger = match ledger_res {
        Ok(l) => l,
        Err(never) => match never {},
    };

    // Empty conversation zone must report 0 tokens (never a 2180 baseline).
    assert_eq!(
        ledger.zone_tokens(ContextZone::Conversation),
        TokenCount::new(0)
    );
    // Used count must never be clamped to capacity (152 > 100).
    assert_eq!(ledger.used(), TokenCount::new(152));
    assert!(ledger.used().get() > 100);

    let unavailable = ContextCapacity::default();
    assert_eq!(
        unavailable,
        ContextCapacity::Unavailable {
            reason: ContextCapacityUnavailable::ModelNotAttached
        }
    );
    assert!(unavailable.is_unavailable());
    assert_eq!(unavailable.known_tokens(), None);
}
