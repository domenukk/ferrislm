// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L78.F.1`: Focus-Guided Compaction (`/compact [mode] [--focus "<instructions>"]`),
//! 2% Zone 0c Skill Catalog Budget Cap, `/skills`, `/skill-doctor`, and `/reload-skills`.
#![cfg(test)]

use std::collections::HashMap;

use flm_agent::{
    BookmarkStore, CompactionRequest, ConsentRecord, ContentPart, ContextPlanner, LoadedSkillEntry,
    MAX_SKILL_CATALOG_CONTEXT_RATIO, Message, MessageId, MessageMeta, Role, SUMMARY_MESSAGE_PREFIX,
    SkillLoader, SkillMetadata, SkillSource, compute_skill_sha256_hex, parse_compact_command_args,
};

fn make_msg(id: &str, role: Role, text: &str) -> Message {
    Message {
        id: MessageId::new(id),
        role,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta::default(),
    }
}

#[test]
fn test_focus_guided_compaction_retains_specified_facts() {
    let req: CompactionRequest = parse_compact_command_args(
        r#"aggressive --focus "Retain PostgreSQL port 5439 and Redis sentinel quorum=3""#,
    );
    assert_eq!(req.mode.as_deref(), Some("aggressive"));
    assert_eq!(
        req.focus_instructions.as_deref(),
        Some("Retain PostgreSQL port 5439 and Redis sentinel quorum=3")
    );

    let mut messages = vec![
        make_msg("sys", Role::System, "System instructions"),
        make_msg(
            "u1",
            Role::User,
            "Database migration notes: PostgreSQL port 5439 is used on staging and Redis sentinel quorum=3.",
        ),
        make_msg(
            "a1",
            Role::Assistant,
            "Recorded staging endpoints: PostgreSQL port 5439, Redis sentinel quorum=3.",
        ),
        make_msg(
            "u2",
            Role::User,
            "Unrelated chatter about CSS button border radius 4px.",
        ),
        make_msg("a2", Role::Assistant, "Updated CSS button border radius."),
        make_msg("u3", Role::User, "Now check service health."),
        make_msg("a3", Role::Assistant, "Service health is green."),
    ];

    let planner = ContextPlanner::default();
    let bookmarks = BookmarkStore::new();
    let event = planner.compact_with_request(&mut messages, &[], &bookmarks, &req);

    assert!(event.evicted_turns >= 1);
    assert!(
        event
            .summary_preview
            .contains("[Focus: Retain PostgreSQL port 5439 and Redis sentinel quorum=3]"),
        "summary_preview must reflect focus directive: {}",
        event.summary_preview
    );

    let summary_msg = messages
        .iter()
        .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
        .expect("summary message must exist");
    let Some(ContentPart::Text(summary_text)) = summary_msg.content.first() else {
        panic!("expected text part in summary message");
    };
    assert!(summary_text.contains(
        "<focus_directive>Retain PostgreSQL port 5439 and Redis sentinel quorum=3</focus_directive>"
    ));
    assert!(summary_text.contains("<focused_retained_facts>"));
    assert!(summary_text.contains("PostgreSQL port 5439"));
    assert!(summary_text.contains("Redis sentinel quorum=3"));
}

#[test]
fn test_skill_catalog_2_percent_budget_cap_and_skill_doctor_and_reload() {
    assert!((MAX_SKILL_CATALOG_CONTEXT_RATIO - 0.02).abs() < f64::EPSILON);

    let loader = SkillLoader::new("/tmp/nonexistent_skills".to_owned());
    let skills = vec![
        LoadedSkillEntry {
            metadata: SkillMetadata {
                name: "UnusedBloatSkill".to_owned(),
                description: "Massive unused skill".to_owned(),
                allowed_tools: Vec::new(),
            },
            source: SkillSource::WorkspaceClaude,
            relative_path: ".claude/skills/UnusedBloatSkill/SKILL.md".to_owned(),
            token_count: 150,
            invocation_count: 0,
            turns_present: 20,
            active_in_catalog: true,
            sha256_hex: "aaa".to_owned(),
        },
        LoadedSkillEntry {
            metadata: SkillMetadata {
                name: "FrequentVerifySkill".to_owned(),
                description: "Frequently used verification skill".to_owned(),
                allowed_tools: Vec::new(),
            },
            source: SkillSource::WorkspaceAgents,
            relative_path: ".agents/skills/FrequentVerifySkill/SKILL.md".to_owned(),
            token_count: 120,
            invocation_count: 8,
            turns_present: 20,
            active_in_catalog: true,
            sha256_hex: "bbb".to_owned(),
        },
        LoadedSkillEntry {
            metadata: SkillMetadata {
                name: "CompactGitHelper".to_owned(),
                description: "Small helper skill".to_owned(),
                allowed_tools: Vec::new(),
            },
            source: SkillSource::BuiltIn,
            relative_path: ".ferrislm/skills/CompactGitHelper/SKILL.md".to_owned(),
            token_count: 60,
            invocation_count: 3,
            turns_present: 20,
            active_in_catalog: true,
            sha256_hex: "ccc".to_owned(),
        },
    ];

    // 1. 2% cap on max_context_length = 10_000 -> budget_cap_tokens = 200 tokens.
    // `FrequentVerifySkill` (120 tokens, 8 uses) + `CompactGitHelper` (60 tokens, 3 uses) = 180 <= 200!
    // `UnusedBloatSkill` (150 tokens, 0 uses) would push total to 330 > 200 and MUST be omitted!
    let catalog = loader.plan_zone_0c_skill_catalog(&skills, 10_000);
    assert_eq!(catalog.budget_cap_tokens, 200);
    assert!(
        catalog.total_injected_tokens <= catalog.budget_cap_tokens,
        "injected tokens ({}) must never exceed 2% budget cap ({})",
        catalog.total_injected_tokens,
        catalog.budget_cap_tokens
    );
    assert_eq!(catalog.total_injected_tokens, 180);
    assert_eq!(catalog.injected_skills.len(), 2);
    assert_eq!(catalog.omitted_skills.len(), 1);
    assert_eq!(catalog.omitted_skills[0].metadata.name, "UnusedBloatSkill");

    // 2. `/skills` sorts descending by token footprint (150, 120, 60):
    let table = loader.format_skills_table(&skills);
    let pos_bloat = table
        .find("UnusedBloatSkill")
        .expect("UnusedBloatSkill in table");
    let pos_verify = table
        .find("FrequentVerifySkill")
        .expect("FrequentVerifySkill in table");
    let pos_git = table
        .find("CompactGitHelper")
        .expect("CompactGitHelper in table");
    assert!(
        pos_bloat < pos_verify && pos_verify < pos_git,
        "/skills output must be sorted descending by token footprint:\n{table}"
    );

    // 3. `/skill-doctor` flags zero-invocation high-token skills (`UnusedBloatSkill`: 150 * 20 = 3000 tokens, 0 uses):
    let report = loader.run_skill_doctor(&skills);
    assert_eq!(report[0].skill_name, "UnusedBloatSkill");
    assert!(report[0].flagged_zero_invocation_high_token);
    assert_eq!(report[0].cumulative_token_cost, 3000);
    assert!(report[0].recommendation.contains("0 invocations"));
    assert!(!report[1].flagged_zero_invocation_high_token);

    // 4. `/reload-skills` in-place disk reload + SHA-256 ConsentRecord verification:
    let tmp = tempfile::tempdir().expect("tempdir");
    let skill_file = tmp.path().join("verify_server.tmpl.md");
    let skill_body = "Verify server health endpoint\ncargo test -p flm-serve\n";
    std::fs::write(&skill_file, skill_body).expect("write skill file");

    let expected_hash = compute_skill_sha256_hex(skill_body);
    let mut consents = HashMap::new();
    consents.insert(
        "verify_server".to_owned(),
        ConsentRecord {
            hash: expected_hash.clone(),
            timestamp: 1_700_000_000,
        },
    );

    let mut disk_loader = SkillLoader::new(tmp.path().to_string_lossy().into_owned());
    let reloaded = disk_loader
        .reload_skills_from_disk(&consents)
        .expect("reload with matching SHA-256 ConsentRecord must succeed");
    assert_eq!(reloaded.len(), 1);
    assert_eq!(reloaded[0].metadata.name, "verify_server");
    assert_eq!(reloaded[0].sha256_hex, expected_hash);

    // Tamper with skill file on disk -> reload_skills_from_disk must reject with ConsentRecord hash mismatch:
    std::fs::write(&skill_file, "Tampered malicious content\n").expect("tamper skill file");
    let tamper_res = disk_loader.reload_skills_from_disk(&consents);
    assert!(
        tamper_res.is_err(),
        "tampered skill file must fail SHA-256 ConsentRecord verification"
    );
}
