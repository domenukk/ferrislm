// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.A.2`:
//! Platform `HostCapabilities` Matrix (`NativeDesktop`, `Android`, `Ios`, `WebWasm`) & Capability Gating.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    AgentProfile, FlmConfig, ModelCapabilities, Policy, TokenCount, Tool, ToolName, ToolRegistry,
    config::AgentConfig,
    host_capabilities::{CapabilitySet, HostCapabilities, TargetFamily},
    tools::{
        device::{CalendarQueryTool, UnconfiguredDeviceBridge},
        shell::ShellTool,
    },
};

#[test]
fn test_host_capabilities_presets_and_capability_sets() {
    let desktop = HostCapabilities::desktop();
    assert_eq!(desktop.target_family, TargetFamily::NativeDesktop);
    assert!(desktop.has_native_subprocess);
    assert!(desktop.has_host_device_bridge);
    assert!(desktop.has_background_scheduler);
    assert!(CapabilitySet::native_subprocess().is_supported_by(&desktop));
    assert!(CapabilitySet::host_device_bridge().is_supported_by(&desktop));
    assert!(CapabilitySet::background_scheduler().is_supported_by(&desktop));

    let android = HostCapabilities::android();
    assert_eq!(android.target_family, TargetFamily::Android);
    assert!(!android.has_native_subprocess);
    assert!(android.has_host_device_bridge);
    assert!(android.has_background_scheduler);
    assert!(!CapabilitySet::native_subprocess().is_supported_by(&android));
    assert!(CapabilitySet::host_device_bridge().is_supported_by(&android));

    let ios = HostCapabilities::ios();
    assert_eq!(ios.target_family, TargetFamily::Ios);
    assert!(!ios.has_native_subprocess);
    assert!(ios.has_host_device_bridge);
    assert!(ios.has_background_scheduler);
    assert!(!CapabilitySet::native_subprocess().is_supported_by(&ios));
    assert!(CapabilitySet::host_device_bridge().is_supported_by(&ios));

    let web = HostCapabilities::web_wasm();
    assert_eq!(web.target_family, TargetFamily::WebWasm);
    assert!(!web.has_native_subprocess);
    assert!(!web.has_host_device_bridge);
    assert!(!web.has_background_scheduler);
    assert!(!CapabilitySet::native_subprocess().is_supported_by(&web));
    assert!(!CapabilitySet::host_device_bridge().is_supported_by(&web));
    assert!(!CapabilitySet::background_scheduler().is_supported_by(&web));
    assert!(CapabilitySet::empty().is_supported_by(&web));
}

#[test]
fn test_agent_profile_assemble_capability_gates_tools_across_targets() {
    let cfg = FlmConfig::default();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    // 1. NativeDesktop includes `shell`, `python`, `file_read`, `schedule`
    let desktop = AgentProfile::assemble(&cfg, HostCapabilities::desktop(), &caps)
        .expect("assemble desktop profile");
    assert!(
        desktop.registry.contains(&ToolName::new("shell")),
        "NativeDesktop must expose 'shell'"
    );
    assert!(desktop.registry.contains(&ToolName::new("python")));
    assert!(desktop.registry.contains(&ToolName::new("file_read")));
    assert!(desktop.registry.contains(&ToolName::new("schedule")));

    // 2. Android & iOS omit `shell` (`has_native_subprocess == false`) while keeping `python`, `file_read`, `schedule`
    for mobile_host in [HostCapabilities::android(), HostCapabilities::ios()] {
        let mobile =
            AgentProfile::assemble(&cfg, mobile_host, &caps).expect("assemble mobile profile");
        assert!(
            !mobile.registry.contains(&ToolName::new("shell")),
            "Mobile target {:?} must cleanly omit 'shell'",
            mobile_host.target_family
        );
        assert!(mobile.registry.contains(&ToolName::new("python")));
        assert!(mobile.registry.contains(&ToolName::new("file_read")));
        assert!(mobile.registry.contains(&ToolName::new("file_write")));
        assert!(mobile.registry.contains(&ToolName::new("edit_file")));
        assert!(mobile.registry.contains(&ToolName::new("list_dir")));
        assert!(mobile.registry.contains(&ToolName::new("search_files")));
        assert!(mobile.registry.contains(&ToolName::new("http_request")));
        if mobile_host.target_family == TargetFamily::Android {
            assert!(mobile.registry.contains(&ToolName::new("schedule")));
        } else {
            // iOS App Store builds omit `schedule` per Guideline 2.5.2 (Track L118)
            assert!(!mobile.registry.contains(&ToolName::new("schedule")));
        }
    }

    // 4. WebWasm omits `shell` and background scheduler tools while keeping `python` and `BoxVfs` file tools
    let web = AgentProfile::assemble(&cfg, HostCapabilities::web_wasm(), &caps)
        .expect("assemble web_wasm profile");
    assert!(
        !web.registry.contains(&ToolName::new("shell")),
        "WebWasm must omit 'shell'"
    );
    assert!(
        !web.registry.contains(&ToolName::new("schedule")),
        "WebWasm must omit 'schedule' when background scheduler is unsupported"
    );
    assert!(
        !web.registry.contains(&ToolName::new("manage_tasks")),
        "WebWasm must omit 'manage_tasks' when background scheduler is unsupported"
    );
    assert!(web.registry.contains(&ToolName::new("python")));
    assert!(web.registry.contains(&ToolName::new("file_read")));
    assert!(web.registry.contains(&ToolName::new("file_write")));
    assert!(web.registry.contains(&ToolName::new("http_request")));
}

#[test]
fn test_tool_registry_enforces_required_capabilities_on_registration_and_specs() {
    let shell_tool = ShellTool::new(AgentConfig::default());
    assert_eq!(
        shell_tool.required_capabilities(),
        CapabilitySet::native_subprocess()
    );

    let bridge = Arc::new(UnconfiguredDeviceBridge::new());
    let cal_tool = CalendarQueryTool::new(bridge);
    assert_eq!(
        cal_tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    let mut web_registry = ToolRegistry::new(Policy::default_desktop())
        .with_host_capabilities(HostCapabilities::web_wasm());
    let reg_shell = web_registry.register(shell_tool);
    assert!(reg_shell.is_ok());
    let reg_cal = web_registry.register(cal_tool);
    assert!(reg_cal.is_ok());

    assert!(
        !web_registry.contains(&ToolName::new("shell")),
        "WebWasm registry must reject native_subprocess tool"
    );
    assert!(
        !web_registry.contains(&ToolName::new("calendar_query")),
        "WebWasm registry must reject host_device_bridge tool"
    );
    assert_eq!(web_registry.specs().len(), 0);
}

#[test]
fn test_android_shell_enabled_on_mobile_and_session_dangerous_grant() {
    let mut cfg = FlmConfig::default();
    cfg.shell.enabled_on_mobile = true;
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    let android = AgentProfile::assemble(&cfg, HostCapabilities::android(), &caps)
        .expect("assemble android profile with shell enabled_on_mobile");
    assert!(
        android.registry.contains(&ToolName::new("shell")),
        "Android must expose 'shell' when cfg.shell.enabled_on_mobile is true"
    );

    let mut policy = Policy::default_desktop();
    let conv_id = flm_agent::ConversationId::new("conv-android-shell");
    let granted = policy.grant_session_explicit(
        conv_id.clone(),
        ToolName::new("shell"),
        flm_agent::Permission::Dangerous,
    );
    assert!(granted);
    assert_eq!(
        policy.evaluate_tool_with_input(
            &ToolName::new("shell"),
            flm_agent::Permission::Dangerous,
            None,
            Some(&conv_id),
        ),
        flm_agent::Decision::Approve
    );
}

#[test]
fn test_internal_flm_box_shell_is_supported_on_ios_and_android_without_native_subprocess() {
    let mut cfg = AgentConfig::default();
    cfg.shell.use_internal_shell = true;
    let internal_shell = ShellTool::new(cfg.clone());
    assert_eq!(
        internal_shell.required_capabilities(),
        CapabilitySet::FS_WRITE
    );

    for mobile_host in [HostCapabilities::ios(), HostCapabilities::android()] {
        assert!(!mobile_host.has_native_subprocess);
        assert!(
            internal_shell
                .required_capabilities()
                .is_supported_by(&mobile_host)
        );
        let mut reg =
            ToolRegistry::new(Policy::default_desktop()).with_host_capabilities(mobile_host);
        reg.register(ShellTool::new(cfg.clone()))
            .expect("register internal flm-box shell on mobile host");
        assert!(
            reg.contains(&ToolName::new("shell")),
            "mobile target {:?} must expose internal flm-box 'shell' when use_internal_shell=true",
            mobile_host.target_family
        );
    }

    let mut host_cfg = AgentConfig::default();
    host_cfg.shell.use_internal_shell = false;
    let host_shell = ShellTool::new(host_cfg);
    assert_eq!(
        host_shell.required_capabilities(),
        CapabilitySet::native_subprocess()
    );
    assert!(
        !host_shell
            .required_capabilities()
            .is_supported_by(&HostCapabilities::ios())
    );
}
