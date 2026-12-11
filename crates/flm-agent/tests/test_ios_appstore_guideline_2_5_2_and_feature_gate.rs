// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for iOS App Store Guideline 2.5.2, Sandbox, Background Automation,
//! UI Visibility Hiding, `feature = "ios-restricted-features"`, and iOS Kernel/XNU/Jetsam/Metal/UUID Invariants (`Track L118`).
#![cfg(test)]

use std::path::Path;

use flm_agent::{
    host_capabilities::TargetFamily,
    ios_appstore_policy::{
        IOS_APPSTORE_ALLOWED_AUTOMATION_TOOLS, IOS_APPSTORE_STRIPPED_PYTHON_BRIDGE_TOOLS,
        IosAppStoreOutcome, IosBackgroundSuspensionState, IosUiVisibilityProfile,
        can_send_process_group_signal, can_spawn_os_subprocess,
        check_background_automation_or_ignore, check_file_write_or_ignore,
        check_python_code_or_ignore, ios_jetsam_phys_footprint_limit_bytes,
        is_ios_appstore_restricted_with_override, is_python_bridge_tool_allowed,
        rebase_ios_container_path,
    },
};

#[test]
fn test_ios_only_scoping_and_non_ios_platforms_completely_unrestricted() {
    // 1. Non-iOS platforms (Android, NativeDesktop, WebWasm) are NEVER restricted by iOS App Store policy,
    //    even when `ios-restricted-features` is false.
    for target in [
        TargetFamily::Android,
        TargetFamily::NativeDesktop,
        TargetFamily::WebWasm,
    ] {
        assert!(!is_ios_appstore_restricted_with_override(target, false));
        let vis = IosUiVisibilityProfile::for_target(target, false);
        assert!(vis.show_background_python_cron_ui);
        assert!(vis.show_remote_script_download_ui);
        assert!(vis.show_server_side_execution_ui);
        assert!(vis.show_in_sandbox_python_ide_ui);
        assert_eq!(
            check_python_code_or_ignore(
                target,
                "import ctypes; ctypes.cdll.LoadLibrary('/System/Library/Private')",
                true,
                false
            ),
            IosAppStoreOutcome::Allowed
        );
        assert_eq!(
            check_file_write_or_ignore(target, Path::new("/tmp/downloaded_plugin.py"), true, false),
            IosAppStoreOutcome::Allowed
        );
        assert_eq!(
            check_background_automation_or_ignore(target, false, true, false),
            IosAppStoreOutcome::Allowed
        );
    }

    // 2. On iOS WITH `ios-restricted-features = true` (non-App-Store build), all Python & background features are unlocked!
    assert!(!is_ios_appstore_restricted_with_override(
        TargetFamily::Ios,
        true
    ));
    let vis_ios_unlocked = IosUiVisibilityProfile::for_target(TargetFamily::Ios, true);
    assert!(vis_ios_unlocked.show_host_pty_and_system_shell_ui);
    assert!(vis_ios_unlocked.show_background_python_cron_ui);
    assert!(vis_ios_unlocked.show_remote_script_download_ui);
    for &tool in IOS_APPSTORE_STRIPPED_PYTHON_BRIDGE_TOOLS {
        assert!(is_python_bridge_tool_allowed(TargetFamily::Ios, tool, true));
    }
}

#[test]
fn test_ios_appstore_build_without_restricted_feature_enforces_guidelines_and_hides_ui() {
    // Default iOS App Store build (`TargetFamily::Ios`, `ios_restricted_features_enabled = false`)
    assert!(is_ios_appstore_restricted_with_override(
        TargetFamily::Ios,
        false
    ));

    // 1. UI Visibility: disabled items are hidden from the UI (`false`), while legal iOS pathways (`true`) remain shown
    let vis = IosUiVisibilityProfile::for_target(TargetFamily::Ios, false);
    assert!(!vis.show_host_pty_and_system_shell_ui);
    assert!(!vis.show_background_python_cron_ui);
    assert!(!vis.show_remote_script_download_ui);
    assert!(vis.show_apple_shortcuts_and_app_intents_ui);
    assert!(vis.show_server_side_execution_ui);
    assert!(vis.show_in_sandbox_python_ide_ui);

    // 2. Python Tool Bridge: prohibited OS/shell/background tools are stripped, while
    //    Apple Shortcuts (`ios_shortcut`, `ios_live_activity`), URL Schemes (`external_intent`),
    //    and Server-Side Execution (`http_request`, `http_fetch`, `web_fetch`) are preserved!
    for &stripped in IOS_APPSTORE_STRIPPED_PYTHON_BRIDGE_TOOLS {
        assert!(
            !is_python_bridge_tool_allowed(TargetFamily::Ios, stripped, false),
            "expected `{stripped}` to be omitted from iOS App Store Python bridge"
        );
    }
    for &allowed in IOS_APPSTORE_ALLOWED_AUTOMATION_TOOLS {
        assert!(
            is_python_bridge_tool_allowed(TargetFamily::Ios, allowed, false),
            "expected legal iOS automation tool `{allowed}` to remain enabled"
        );
    }

    // 2b. ToolRegistry::is_tool_enabled & is_tool_enabled_for_scope also hide stripped tools
    //     from the main LLM tool catalog and Python scope when TargetFamily::Ios is active:
    let ios_reg = flm_agent::ToolRegistry::new(flm_agent::Policy::default())
        .with_host_capabilities(flm_agent::HostCapabilities::ios());
    for &stripped in IOS_APPSTORE_STRIPPED_PYTHON_BRIDGE_TOOLS {
        assert!(
            !ios_reg.is_tool_enabled(stripped),
            "expected ToolRegistry::is_tool_enabled(`{stripped}`) to be false on iOS App Store build"
        );
    }
    for &allowed in IOS_APPSTORE_ALLOWED_AUTOMATION_TOOLS {
        assert!(
            ios_reg.is_tool_enabled(allowed),
            "expected ToolRegistry::is_tool_enabled(`{allowed}`) to be true on iOS App Store build"
        );
    }

    // 3. Internal App Logic & Local IDE Python (math, parsing, local in-sandbox scripts) is ALLOWED:
    assert_eq!(
        check_python_code_or_ignore(
            TargetFamily::Ios,
            "data = [x * x for x in range(10)]\nprint(sum(data))",
            false,
            false
        ),
        IosAppStoreOutcome::Allowed
    );

    // 4. Private APIs, iOS System Paths, and Network-Tainted Dynamic `exec()` (Guideline 2.5.2)
    //    are logged to `flm_ios_syslog` and silently ignored (`IgnoredWithSyslog`):
    assert!(
        check_python_code_or_ignore(
            TargetFamily::Ios,
            "objc.lookUpClass('LSApplicationWorkspace')",
            false,
            false
        )
        .is_ignored()
    );
    assert!(
        check_python_code_or_ignore(
            TargetFamily::Ios,
            "open('/var/mobile/Library/Preferences/com.apple.springboard.plist')",
            false,
            false
        )
        .is_ignored()
    );
    assert!(
        check_python_code_or_ignore(
            TargetFamily::Ios,
            "exec(downloaded_payload)",
            true, // network_tainted == true!
            false
        )
        .is_ignored()
    );

    // 5. Guideline 2.5.2 File Writes: writing `.json`/`.txt` when network_tainted is allowed,
    //    but writing downloaded `.py` / `.sh` / `.dylib` when network_tainted is silently ignored:
    assert_eq!(
        check_file_write_or_ignore(
            TargetFamily::Ios,
            Path::new("workspace/notes.json"),
            true,
            false
        ),
        IosAppStoreOutcome::Allowed
    );
    assert!(
        check_file_write_or_ignore(
            TargetFamily::Ios,
            Path::new("workspace/fetched_plugin.py"),
            true,
            false
        )
        .is_ignored()
    );

    // 6. Persistent Background Python Automation is logged to syslog and ignored, whereas
    //    foreground bundled scripts (`bundle://scripts/`) are allowed:
    assert!(
        check_background_automation_or_ignore(TargetFamily::Ios, true, true, false).is_ignored()
    );
    assert_eq!(
        check_background_automation_or_ignore(TargetFamily::Ios, true, false, false),
        IosAppStoreOutcome::Allowed
    );
}

#[test]
fn test_ios_kernel_no_fork_jetsam_metal_background_and_container_uuid_relocation() {
    // 1. XNU Seatbelt: no fork/posix_spawn and no negative-PGID kill(-pgid) on iOS
    assert!(!can_spawn_os_subprocess(TargetFamily::Ios));
    assert!(!can_send_process_group_signal(TargetFamily::Ios));
    assert!(can_spawn_os_subprocess(TargetFamily::NativeDesktop));
    assert!(can_send_process_group_signal(TargetFamily::NativeDesktop));

    // 2. Jetsam phys_footprint ceiling (55% standard vs 65% with increased-memory-limit entitlement)
    let eight_gib = 8 * 1024 * 1024 * 1024u64;
    let std_limit = ios_jetsam_phys_footprint_limit_bytes(eight_gib, false);
    let ent_limit = ios_jetsam_phys_footprint_limit_bytes(eight_gib, true);
    assert!(ent_limit > std_limit);
    assert_eq!(std_limit, eight_gib.wrapping_div(100).saturating_mul(55));
    assert_eq!(ent_limit, eight_gib.wrapping_div(100).saturating_mul(65));

    // 3. Metal background GPU submission gate & 0xdead10cc lock flush
    let suspend = IosBackgroundSuspensionState::new();
    assert!(suspend.can_submit_gpu_command_buffer());
    suspend.enter_background();
    assert!(!suspend.can_submit_gpu_command_buffer());
    assert!(suspend.are_file_locks_flushed_for_suspend());
    suspend.enter_foreground();
    assert!(suspend.can_submit_gpu_command_buffer());

    // 4. App Store update Container UUID rotation (`rebase_ios_container_path`)
    let old_path = Path::new(
        "/var/mobile/Containers/Data/Application/11111111-2222-3333-4444-555555555555/Documents/models/qwen3.flm",
    );
    let new_root =
        Path::new("/var/mobile/Containers/Data/Application/AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE");
    let rebased = rebase_ios_container_path(old_path, new_root);
    assert_eq!(
        rebased,
        Path::new(
            "/var/mobile/Containers/Data/Application/AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE/Documents/models/qwen3.flm"
        )
    );
}
