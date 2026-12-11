// verification-level: V5
//! Integration tests for `L79.A.2`: `SkillLoader` progressive disclosure (`Zone 0c` metadata-only
//! at `t = 0`), on-demand body loading upon trigger, and `narrow_capabilities` (`skill_cannot_widen_parent_capabilities`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{AgentProfile, CapabilitySet, HostCapabilities, ModelCapabilities, SkillSource};
use flm_chat::{ChatApp, ChatConfig, MockBackend};
use flm_config::FlmConfig;

#[tokio::test]
async fn skill_cannot_widen_parent_capabilities() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let agents_skill_dir = temp.path().join(".agents/skills/security_audit");
    let claude_skill_dir = temp.path().join(".claude/skills");
    let ferris_skill_dir = temp.path().join(".ferrislm/skills");
    std::fs::create_dir_all(&agents_skill_dir).expect("create .agents/skills/security_audit");
    std::fs::create_dir_all(&claude_skill_dir).expect("create .claude/skills");
    std::fs::create_dir_all(&ferris_skill_dir).expect("create .ferrislm/skills");

    let secret_body_sentence =
        "DETAILED_BODY_STEP_99_EXECUTE_STATIC_TAINT_ANALYSIS_ON_ALL_ENDPOINTS";
    let skill_md = format!(
        "---\n\
         name: security_audit\n\
         description: Audit codebase for injection vulnerabilities\n\
         triggers: [audit security, check taint]\n\
         allowed_tools: [file_read, shell, file_write]\n\
         ---\n\
         # Security Audit Instructions\n\
         {secret_body_sentence}\n"
    );
    std::fs::write(agents_skill_dir.join("SKILL.md"), &skill_md).expect("write SKILL.md");
    std::fs::write(
        claude_skill_dir.join("doc_helper.md"),
        "---\nname: doc_helper\ndescription: Format Rust docstrings\ntriggers: [format docs]\nallowed_tools: [file_read]\n---\nBody of doc_helper\n",
    )
    .expect("write doc_helper.md");
    std::fs::write(
        ferris_skill_dir.join("perf_tuner.tmpl.md"),
        "---\nname: perf_tuner\ndescription: Tune WGSL workgroups\ntriggers: [tune wgsl]\nallowed_tools: [file_read]\n---\nBody of perf_tuner\n",
    )
    .expect("write perf_tuner.tmpl.md");

    // 1. Assemble via AgentProfile::assemble and open ChatApp at t = 0
    let mut cfg = FlmConfig::default();
    cfg.sandbox.app_local_root = temp.path().to_string_lossy().to_string();
    let assembled = AgentProfile::assemble(
        &cfg,
        HostCapabilities::desktop(),
        &ModelCapabilities::default(),
    )
    .expect("assemble AgentProfile");

    let workspace_skills_count = assembled
        .zone_0c_skills
        .injected_skills
        .iter()
        .filter(|s| {
            matches!(
                s.source,
                SkillSource::WorkspaceAgents
                    | SkillSource::WorkspaceClaude
                    | SkillSource::WorkspaceFerrisLm
            )
        })
        .count();
    assert_eq!(workspace_skills_count, 3);
    assert!(
        assembled
            .system_prompt
            .full_rendered
            .contains("security_audit"),
        "Zone 0c at t=0 must contain frontmatter skill name"
    );
    assert!(
        assembled
            .system_prompt
            .full_rendered
            .contains("Audit codebase for injection vulnerabilities"),
        "Zone 0c at t=0 must contain frontmatter description"
    );
    assert!(
        !assembled
            .system_prompt
            .full_rendered
            .contains(secret_body_sentence),
        "Zone 0c at t=0 must NEVER inject the full SKILL.md instruction body"
    );

    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 500));
    let mut chat_cfg = ChatConfig::new(temp.path());
    chat_cfg.workdir = temp.path().to_path_buf();
    let app = ChatApp::open(chat_cfg, backend)
        .await
        .expect("open ChatApp");
    let zone_0c = app.zone_0c_skill_catalog();
    assert!(zone_0c.contains("security_audit"));
    assert!(zone_0c.contains("doc_helper"));
    assert!(zone_0c.contains("perf_tuner"));
    assert!(!zone_0c.contains(secret_body_sentence));

    // 2. On-demand body loading upon trigger AND capability narrowing (`allowed_tools ∩ parent_capabilities`):
    // Parent only grants FS_READ (no SHELL_EXEC, no FS_WRITE).
    // Even though security_audit's frontmatter requests `allowed_tools: [file_read, shell, file_write]`,
    // narrow_capability_set / narrow_capabilities MUST strip `shell` and `file_write`!
    let parent_caps = CapabilitySet::FS_READ;
    let triggered = app
        .trigger_skill_for_turn("Please audit security of this crate", parent_caps)
        .await
        .expect("trigger_skill_for_turn")
        .expect("must match trigger 'audit security'");

    let (meta, loaded_body, narrowed_caps, _narrowed_policy) = triggered;
    assert_eq!(meta.name, "security_audit");
    assert!(
        loaded_body.contains(secret_body_sentence),
        "on-demand trigger must lazy-load full SKILL.md instruction body"
    );
    assert!(
        narrowed_caps.is_subset_of(&parent_caps),
        "narrowed CapabilitySet ({narrowed_caps:?}) must be a subset of parent_caps ({parent_caps:?})"
    );
    assert!(
        !narrowed_caps.contains(CapabilitySet::SHELL_EXEC),
        "skill must never widen parent capabilities to include SHELL_EXEC"
    );
    assert!(
        !narrowed_caps.contains(CapabilitySet::FS_WRITE),
        "skill must never widen parent capabilities to include FS_WRITE"
    );
    assert!(narrowed_caps.contains(CapabilitySet::FS_READ));
}
