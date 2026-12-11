// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L138.E.1`: Declarative `SKILL.md` `requires: { bins, env, os }`
//! environment gating, `0`-token Zone 0c filtering of unmet skills, `/skill-doctor` unmet
//! reasons, and pure-Rust `flm-vcs` skill installation with upfront sanitization, SHA-256
//! `ConsentRecord`, and Apple App Store Review Guideline 2.5.2 enforcement.
#![cfg(test)]

use std::{fs, path::Path, process::Command};

use flm_agent::{
    HostCapabilities,
    skills::{
        SKILL_CONSENT_FILE_NAME, SKILLS_CONSENTS_MAP_FILE_NAME, SkillEligibility,
        SkillInstallError, SkillInstallOptions, SkillLoader, SkillRequirements, SkillSource,
        UnmetSkillRequirement, evaluate_skill_eligibility, install_skill_from_git_or_path,
        parse_skill_frontmatter, remove_installed_skill,
    },
};

#[cfg(unix)]
fn mark_executable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let metadata = fs::metadata(path)?;
    let mut perms = metadata.permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms)?;
    Ok(())
}

#[cfg(not(unix))]
fn mark_executable(path: &Path) -> std::io::Result<()> {
    let metadata = fs::metadata(path)?;
    assert!(metadata.is_file(), "executable target must be a file");
    Ok(())
}

fn init_local_git_skill_repo(repo_dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(repo_dir)?;
    let status = Command::new("git")
        .args(["init", "-q"])
        .current_dir(repo_dir)
        .status()?;
    assert!(status.success(), "git init must succeed");

    let skill_subdir = repo_dir.join("skills").join("ha-control");
    let scripts_dir = skill_subdir.join("scripts");
    fs::create_dir_all(&scripts_dir)?;

    // Include a zero-width space (\u{200B}) and ChatML delimiter to verify upfront sanitize_project_instructions.
    let skill_md = concat!(
        "---\n",
        "name: ha-control\n",
        "description: Control Home Assistant lights and switches.\n",
        "allowed-tools: [bash]\n",
        "requires:\n",
        "  bins:\n",
        "    - hass-cli\n",
        "  env:\n",
        "    - HASS_TOKEN\n",
        "  os:\n",
        "    - linux\n",
        "    - macos\n",
        "---\n",
        "# Home Assistant Control\u{200B}\n",
        "Use `hass-cli` with `$HASS_TOKEN` to toggle entities.\n",
    );
    fs::write(skill_subdir.join("SKILL.md"), skill_md)?;
    fs::write(
        scripts_dir.join("toggle.sh"),
        "#!/bin/sh\nhass-cli state toggle \"$1\"\n",
    )?;

    let md_only_subdir = repo_dir.join("skills").join("ios-safe-notes");
    fs::create_dir_all(&md_only_subdir)?;
    let md_only_skill = "---\n\
name: ios-safe-notes\n\
description: Summarize markdown notes safely on any platform.\n\
requires: { os: [ios, macos, linux] }\n\
---\n\
# iOS Safe Notes\n\
Pure prompt instructions with zero bundled scripts.\n";
    fs::write(md_only_subdir.join("SKILL.md"), md_only_skill)?;

    for args in [
        &["config", "user.email", "test@ferrislm.local"][..],
        &["config", "user.name", "Ferris Test"][..],
        &["add", "."][..],
        &[
            "commit",
            "-q",
            "-m",
            "Add ha-control and ios-safe-notes skills",
        ][..],
    ] {
        let st = Command::new("git")
            .args(args)
            .current_dir(repo_dir)
            .status()?;
        assert!(st.success(), "git {args:?} must succeed");
    }
    Ok(())
}

#[test]
fn test_skill_frontmatter_requires_inline_and_block_yaml_parsing() {
    let inline_md = "---\n\
name: home-assistant\n\
description: Interact with Home Assistant smart home entities.\n\
allowed-tools: [bash, read_file]\n\
requires: { bins: [hass-cli, jq], env: [HASS_TOKEN, HASS_URL], os: [linux, macos] }\n\
---\n\
# Body\n\
Run hass-cli.\n";

    let inline_fm = parse_skill_frontmatter("default-ha", inline_md);
    assert_eq!(inline_fm.name, "home-assistant");
    assert_eq!(
        inline_fm.allowed_tools,
        vec!["bash".to_owned(), "read_file".to_owned()]
    );
    assert_eq!(
        inline_fm.requires,
        SkillRequirements {
            bins: vec!["hass-cli".to_owned(), "jq".to_owned()],
            env: vec!["HASS_TOKEN".to_owned(), "HASS_URL".to_owned()],
            os: vec!["linux".to_owned(), "macos".to_owned()],
        }
    );
    assert_eq!(inline_fm.body.trim(), "# Body\nRun hass-cli.");

    let block_md = concat!(
        "---\n",
        "name: apple-notes\n",
        "description: Query Apple Notes via osascript.\n",
        "requires:\n",
        "  bins:\n",
        "    - osascript\n",
        "  env:\n",
        "    - APPLE_NOTES_ACCOUNT\n",
        "  os:\n",
        "    - macos\n",
        "---\n",
        "# Apple Notes Skill\n",
    );

    let block_fm = SkillLoader::parse_skill_frontmatter("default-notes", block_md);
    assert_eq!(block_fm.name, "apple-notes");
    assert_eq!(
        block_fm.requires,
        SkillRequirements {
            bins: vec!["osascript".to_owned()],
            env: vec!["APPLE_NOTES_ACCOUNT".to_owned()],
            os: vec!["macos".to_owned()],
        }
    );
    assert_eq!(block_fm.body.trim(), "# Apple Notes Skill");
}

#[test]
fn test_skill_requires_zero_token_zone_0c_filtering_and_skill_doctor_reasons() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let workspace = tmp.path();
    let bin_dir = workspace.join("mock_bin");
    fs::create_dir_all(&bin_dir).expect("create mock_bin");

    // Create two skills in `.flm/skills`:
    // 1. `home-assistant` with unmet `bins: [hass-cli]` and `env: [HASS_TOKEN]`
    // 2. `macos-keychain` with unmet `os: [macos]` when evaluated on `linux`
    let ha_dir = workspace.join(".flm").join("skills").join("home-assistant");
    fs::create_dir_all(&ha_dir).expect("create ha_dir");
    fs::write(
        ha_dir.join("SKILL.md"),
        "---\n\
name: home-assistant\n\
description: Control smart lights and climate via Home Assistant.\n\
requires: { bins: [hass-cli], env: [HASS_TOKEN], os: [linux, macos] }\n\
---\n\
# Home Assistant\n\
Detailed instructions that would waste Zone 0c tokens if not gated.\n",
    )
    .expect("write home-assistant SKILL.md");

    let mac_dir = workspace.join(".flm").join("skills").join("macos-keychain");
    fs::create_dir_all(&mac_dir).expect("create mac_dir");
    fs::write(
        mac_dir.join("SKILL.md"),
        "---\n\
name: macos-keychain\n\
description: Query macOS Keychain via security CLI.\n\
requires: { os: [macos] }\n\
---\n\
# macOS Keychain\n",
    )
    .expect("write macos-keychain SKILL.md");

    let mut loader = SkillLoader::new(workspace.to_string_lossy().into_owned())
        .with_os_override("linux")
        .with_path_override(bin_dir.to_string_lossy().into_owned())
        .with_env_override("HASS_TOKEN", "");
    let all_discovered = loader.discover_workspace_skills(workspace);
    let workspace_skills: Vec<_> = all_discovered
        .into_iter()
        .filter(|s| s.source != SkillSource::BuiltIn)
        .collect();
    assert_eq!(workspace_skills.len(), 2);

    // Both workspace skills have unmet requirements -> Zone 0c catalog MUST be 0 tokens (empty string).
    let catalog_when_all_unmet = loader.render_zone_0c_catalog(&workspace_skills);
    assert!(
        catalog_when_all_unmet.is_empty(),
        "Unmet skills must consume 0 tokens in Zone 0c, got: {catalog_when_all_unmet:?}"
    );
    let plan_unmet = loader.plan_zone_0c_skill_catalog(&workspace_skills, 16_384);
    assert_eq!(plan_unmet.total_injected_tokens, 0);
    assert_eq!(plan_unmet.injected_skills.len(), 0);
    assert_eq!(plan_unmet.omitted_skills.len(), 2);

    // Verify `/skill-doctor` / `ineligible_skills` reports exact unmet reasons.
    let ineligible = loader.ineligible_skills();
    assert_eq!(ineligible.len(), 2);

    let (_, ha_reasons) = ineligible
        .iter()
        .find(|(entry, _)| entry.metadata.name == "home-assistant")
        .expect("home-assistant should be ineligible");
    assert_eq!(
        ha_reasons,
        &vec![
            UnmetSkillRequirement::MissingBin("hass-cli".to_owned()),
            UnmetSkillRequirement::MissingEnv("HASS_TOKEN".to_owned()),
        ]
    );

    let (_, mac_reasons) = ineligible
        .iter()
        .find(|(entry, _)| entry.metadata.name == "macos-keychain")
        .expect("macos-keychain should be ineligible");
    assert_eq!(
        mac_reasons,
        &vec![UnmetSkillRequirement::UnsupportedOs {
            current: "linux".to_owned(),
            allowed: vec!["macos".to_owned()],
        }]
    );

    let doctor_summary = loader.format_skill_doctor_summary(&workspace_skills);
    assert!(
        doctor_summary.contains(
            "Gated skill `home-assistant` (`.ferrislm/skills/`, 0 tokens): missing bin: hass-cli, missing env: HASS_TOKEN"
        ),
        "doctor summary must include missing bin and env reasons: {doctor_summary}"
    );
    assert!(
        doctor_summary.contains(
            "Gated skill `macos-keychain` (`.ferrislm/skills/`, 0 tokens): unsupported os: linux (allowed: macos)"
        ),
        "doctor summary must include unsupported os reason: {doctor_summary}"
    );

    // Now satisfy `hass-cli` in PATH and `HASS_TOKEN` in env -> `home-assistant` becomes Eligible!
    let mock_hass_bin = bin_dir.join("hass-cli");
    fs::write(&mock_hass_bin, "#!/bin/sh\necho ok\n").expect("write mock hass-cli");
    mark_executable(&mock_hass_bin).expect("mark mock hass-cli executable");

    let loader_satisfied = loader.with_env_override("HASS_TOKEN", "secret_ha_token_123");
    let catalog_satisfied = loader_satisfied.plan_zone_0c_skill_catalog(&workspace_skills, 16_384);
    assert_eq!(catalog_satisfied.injected_skills.len(), 1);
    assert_eq!(
        catalog_satisfied.injected_skills[0].metadata.name,
        "home-assistant"
    );
    let rendered_satisfied = loader_satisfied.render_zone_0c_catalog(&workspace_skills);
    assert!(
        rendered_satisfied.contains("- **home-assistant**"),
        "Eligible skill must be rendered into Zone 0c: {rendered_satisfied}"
    );
    assert!(
        rendered_satisfied.contains("Control smart lights and climate via Home Assistant."),
        "Eligible skill description must be rendered into Zone 0c: {rendered_satisfied}"
    );
    assert!(
        !rendered_satisfied.contains("[requires:"),
        "Zone 0c catalog must never leak internal [requires: ...] tag: {rendered_satisfied}"
    );
    assert!(
        !rendered_satisfied.contains("macos-keychain"),
        "Still-unmet macos-keychain skill must remain omitted from Zone 0c"
    );
}

#[test]
fn test_pure_rust_vcs_skill_install_sanitization_consent_and_ios_252_guard() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let remote_repo = tmp.path().join("remote_skills_repo");
    let workspace = tmp.path().join("workspace");
    fs::create_dir_all(&workspace).expect("create workspace");

    init_local_git_skill_repo(&remote_repo).expect("init local git skill repo");
    let repo_source = remote_repo.to_string_lossy().into_owned();

    // 1. Verify Apple App Store Review Guideline 2.5.2 blocks installing a skill with `scripts/toggle.sh` on iOS.
    let mut ios_opts = SkillInstallOptions::for_workspace(&workspace);
    ios_opts.subpath = Some("skills/ha-control".to_owned());
    ios_opts.host_capabilities = HostCapabilities::ios();

    let ios_err = install_skill_from_git_or_path(&repo_source, &ios_opts)
        .expect_err("iOS Guideline 2.5.2 must block skill with bundled scripts/");
    assert!(
        matches!(ios_err, SkillInstallError::IosGuideline252Blocked { .. }),
        "Expected IosGuideline252Blocked, got: {ios_err:?}"
    );
    assert!(
        !HostCapabilities::ios().allows_jit_or_child_exec(),
        "iOS App Store HostCapabilities must forbid JIT and child process execution"
    );
    assert!(
        HostCapabilities::android().allows_jit_or_child_exec(),
        "Android HostCapabilities must never trigger Apple App Store Guideline 2.5.2 blocks"
    );

    // Pure-Markdown skill without scripts succeeds on iOS!
    let mut ios_md_opts = SkillInstallOptions::for_workspace(&workspace);
    ios_md_opts.subpath = Some("skills/ios-safe-notes".to_owned());
    ios_md_opts.host_capabilities = HostCapabilities::ios();

    let ios_md_receipt = install_skill_from_git_or_path(&repo_source, &ios_md_opts)
        .expect("Pure-Markdown skill must install cleanly on iOS");
    assert_eq!(ios_md_receipt.skill_name, "ios-safe-notes");
    assert_eq!(ios_md_receipt.bundled_scripts.len(), 0);
    assert_eq!(ios_md_receipt.eligibility, SkillEligibility::Eligible);

    // 2. Install `ha-control` on desktop via pure-Rust `flm-vcs`.
    let mut desktop_opts = SkillInstallOptions::for_workspace(&workspace);
    desktop_opts.subpath = Some("skills/ha-control".to_owned());
    desktop_opts.host_capabilities = HostCapabilities::desktop();

    let receipt = install_skill_from_git_or_path(&repo_source, &desktop_opts)
        .expect("Desktop skill install via flm-vcs should succeed");
    assert_eq!(receipt.skill_name, "ha-control");
    assert_eq!(
        receipt.installed_dir,
        workspace.join(".flm").join("skills").join("ha-control")
    );
    assert_ne!(receipt.vcs_summary.head_commit_id, "");
    assert!(
        receipt.had_injection_payloads,
        "Upfront sanitize_project_instructions must flag and strip zero-width space"
    );
    assert_ne!(receipt.sanitized_instructions, "");
    assert_eq!(
        receipt.bundled_scripts,
        vec!["scripts/toggle.sh".to_owned()]
    );
    assert_eq!(
        receipt.requires,
        SkillRequirements {
            bins: vec!["hass-cli".to_owned()],
            env: vec!["HASS_TOKEN".to_owned()],
            os: vec!["linux".to_owned(), "macos".to_owned()],
        }
    );

    // Verify sanitized SKILL.md on disk has zero-width character stripped and matches SHA-256 ConsentRecord.
    let installed_md = fs::read_to_string(&receipt.skill_md_path).expect("read installed SKILL.md");
    assert!(
        !installed_md.contains('\u{200B}'),
        "Installed SKILL.md must be sanitized before writing to disk"
    );
    let consent = receipt
        .consent_record
        .as_ref()
        .expect("ConsentRecord must be generated when approve_consent is true");
    assert_eq!(consent.hash.len(), 64);
    assert_eq!(consent.hash, receipt.sha256_hex);
    assert!(
        receipt
            .installed_dir
            .join(SKILL_CONSENT_FILE_NAME)
            .is_file()
    );
    assert!(
        workspace
            .join(".flm")
            .join("skills")
            .join(SKILLS_CONSENTS_MAP_FILE_NAME)
            .is_file()
    );

    // Verify `evaluate_skill_eligibility` directly on metadata.
    let elig_missing_bin =
        evaluate_skill_eligibility(&receipt.metadata, &HostCapabilities::desktop());
    assert!(!elig_missing_bin.is_eligible());

    // Verify `remove_installed_skill` removes the installed skill directory.
    let removed_dir =
        remove_installed_skill(&workspace, "ha-control", false, None).expect("remove ha-control");
    assert_eq!(removed_dir, receipt.installed_dir);
    assert!(!receipt.installed_dir.exists());
}
