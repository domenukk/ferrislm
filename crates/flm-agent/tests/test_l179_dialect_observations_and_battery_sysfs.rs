// verification-level: V5
//! Acceptance tests for `L179.B` items 3 and 5:
//! - Dialect-aware `malformed_tool_call.tmpl.md` across `ChatMlJson`, `BailingXml`, `QwenXml`,
//!   `MiniCpmXml`, `Gemma4`, `DeepSeek3`, `Ministral`, `Harmony`, and `Native`, plus byte-identical
//!   mirror parity with repo-root `prompts/hooks/malformed_tool_call.tmpl.md`.
//! - Honest desktop battery telemetry (`Option<u8>` + `DevicePowerSource`) in
//!   [`SystemHostDeviceBridge::probe_os_device_status_from_sysfs`] across battery-present and
//!   battery-absent sysfs layouts.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    error::Error,
    fs,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
};

use flm_agent::{
    AgentLoop, BackendCaps, ContentPart, DevicePowerSource, DeviceStatusPolicy, DeviceStatusTool,
    ExecutionPath, FinishReason, GenerateFuture, GenerateRequest, GenerationHandle,
    HostDeviceBridge, InferenceBackend, MODEL_ID_EDGE0_35B, Message, NextEventFuture, Policy, Role,
    SharedWorkspaceContext, SystemHostDeviceBridge, TokenCount, TokenEvent, Tool, ToolRegistry,
    WorkspaceContext,
    agent_loop::{MalformedToolCallDialect, render_malformed_tool_call_observation},
    parser::{MalformedToolCall, MalformedToolCallReason},
    tools::{BatteryChargingStatus, CalculatorTool},
};
use flm_tokenizer::chat_template::ToolCallFormat;

const MOCK_CTX_TOKENS: u32 = 8192;

#[derive(Debug)]
struct VecHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for VecHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct DialectScriptedBackend {
    model_id: String,
    caps: BackendCaps,
    turns: Mutex<Vec<String>>,
}

impl DialectScriptedBackend {
    fn new(model_id: &str, execution_path: ExecutionPath, turns: Vec<&str>) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CTX_TOKENS),
                execution_path,
            },
            turns: Mutex::new(turns.into_iter().map(str::to_owned).collect()),
        }
    }
}

impl InferenceBackend for DialectScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let next_text = {
            let mut guard = self.turns.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.is_empty() {
                String::new()
            } else {
                guard.remove(0)
            }
        };
        let events = vec![TokenEvent::Content(next_text), TokenEvent::Finish];
        Box::pin(async move {
            let h: Box<dyn GenerationHandle> = Box::new(VecHandle {
                events: events.into_iter(),
            });
            Ok(h)
        })
    }
}

fn sample_problem() -> Vec<MalformedToolCall> {
    vec![MalformedToolCall {
        reason: MalformedToolCallReason::UnparseableArguments,
        name: Some("file_read".to_owned()),
        raw_excerpt: "<tool_call>broken</tool_call>".to_owned(),
    }]
}

fn first_tool_error_observation(messages: &[Message]) -> Option<&str> {
    messages
        .iter()
        .filter(|m| m.role == Role::User)
        .flat_map(|m| &m.content)
        .find_map(|part| match part {
            ContentPart::Text(text) if text.contains("<tool_error>") => Some(text.as_str()),
            _ => None,
        })
}

#[test]
fn malformed_tool_call_renders_distinct_format_for_json_xml_and_native_dialects()
-> Result<(), Box<dyn Error>> {
    let problems = sample_problem();
    let tools = vec!["shell".to_owned(), "file_read".to_owned()];

    let json_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        2,
        MalformedToolCallDialect::ChatMlJson,
    )?;
    assert!(json_obs.contains("<tool_error>"));
    assert!(json_obs.contains(r#"<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>"#));
    assert!(!json_obs.contains("<arg_key>"));
    assert!(!json_obs.contains("<function="));
    assert!(json_obs.contains("Valid tools: file_read, shell"));

    let bailing_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::from(ToolCallFormat::BailingXml),
    )?;
    assert!(bailing_obs.contains("<arg_key><arg></arg_key>"));
    assert!(bailing_obs.contains("<arg_value><val></arg_value>"));
    assert!(!bailing_obs.contains(r#""arguments":"#));

    let qwen_xml_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::from(ToolCallFormat::QwenXml),
    )?;
    assert!(qwen_xml_obs.contains("<function=<tool>>"));
    assert!(qwen_xml_obs.contains("<parameter=<arg>>"));
    assert!(!qwen_xml_obs.contains(r#""arguments":"#));

    let minicpm_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::from(ToolCallFormat::MiniCpmXml),
    )?;
    assert!(
        minicpm_obs
            .contains(r#"<function name="<tool>"><param name="<arg>"><val></param></function>"#)
    );
    assert!(!minicpm_obs.contains(r#""arguments":"#));

    let gemma_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::from(ToolCallFormat::Gemma4),
    )?;
    assert!(gemma_obs.contains("<|tool_call>call:<tool>{<arg>:<val>}<tool_call|>"));

    let deepseek_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::from(ToolCallFormat::DeepSeek3),
    )?;
    assert!(deepseek_obs.contains("<｜tool▁calls▁begin｜>"));

    let ministral_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::from(ToolCallFormat::Ministral),
    )?;
    assert!(ministral_obs.contains("[TOOL_CALLS]"));

    let harmony_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::from(ToolCallFormat::Harmony),
    )?;
    assert!(harmony_obs.contains("to=functions.<tool>"));

    let native_obs = render_malformed_tool_call_observation(
        &problems,
        &tools,
        1,
        MalformedToolCallDialect::Native,
    )?;
    assert!(native_obs.contains("native function call"));
    assert!(!native_obs.contains("<tool_call>"));
    Ok(())
}

#[test]
fn malformed_tool_call_template_files_are_byte_identical() -> Result<(), Box<dyn Error>> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crate_tmpl = manifest_dir.join("prompts/hooks/malformed_tool_call.tmpl.md");
    let root_dir = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or("missing workspace root")?;
    let root_tmpl = root_dir.join("prompts/hooks/malformed_tool_call.tmpl.md");
    let crate_bytes = fs::read(&crate_tmpl)?;
    let root_bytes = fs::read(&root_tmpl)?;
    assert_eq!(
        crate_bytes, root_bytes,
        "crate and repo-root malformed_tool_call.tmpl.md must remain byte-identical"
    );
    Ok(())
}

#[tokio::test]
async fn agent_loop_injects_xml_dialect_hint_for_qwen_xml_and_bailing_models()
-> Result<(), Box<dyn Error>> {
    let ws_dir = tempfile::tempdir()?;
    let mut reg = ToolRegistry::new(Policy::default());
    reg.set_workspace_context(SharedWorkspaceContext::new(WorkspaceContext::new(
        ws_dir.path(),
    )?));
    reg.register(CalculatorTool::new())?;
    let agent = AgentLoop::new(reg);

    let qwen_backend = DialectScriptedBackend::new(
        "Qwen3.5-4B-Instruct",
        ExecutionPath::GpuVulkan,
        vec![
            "<tool_call>{\"arguments\": \"bad\"}</tool_call>",
            "<tool_call>\n<function=calculator>\n<parameter=expression>\n6*7\n</parameter>\n</function>\n</tool_call>",
            "42",
        ],
    );
    let qwen_outcome = agent
        .run(&qwen_backend, vec![Message::user("compute 6*7")])
        .await;
    assert_eq!(qwen_outcome.finish_reason, FinishReason::Stop);
    let qwen_err = first_tool_error_observation(&qwen_outcome.messages)
        .ok_or("Qwen3.5 must receive <tool_error> observation")?;
    assert!(
        qwen_err.contains("<function=<tool>>") && qwen_err.contains("<parameter=<arg>>"),
        "Qwen3.5 observation must guide model with QwenXml tags, got: {qwen_err}"
    );
    assert!(!qwen_err.contains(r#""arguments": {...}"#));

    let bailing_backend = DialectScriptedBackend::new(
        "Ling-mini-bailing-v3",
        ExecutionPath::GpuVulkan,
        vec![
            "<tool_call>{}</tool_call>",
            "<tool_call>calculator\n<arg_key>expression</arg_key>\n<arg_value>7*8</arg_value>\n</tool_call>",
            "56",
        ],
    );
    let bailing_outcome = agent
        .run(&bailing_backend, vec![Message::user("compute 7*8")])
        .await;
    assert_eq!(bailing_outcome.finish_reason, FinishReason::Stop);
    let bailing_err = first_tool_error_observation(&bailing_outcome.messages)
        .ok_or("Bailing must receive <tool_error> observation")?;
    assert!(
        bailing_err.contains("<arg_key><arg></arg_key>"),
        "Bailing observation must guide model with BailingXml tags, got: {bailing_err}"
    );
    Ok(())
}

#[tokio::test]
async fn sysfs_battery_absent_and_present_layouts_report_honest_telemetry()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;

    // 1. AC desktop with AC0/online=1 and zero system BAT* directories -> None + AcMains.
    let ac_only_dir = temp.path().join("ac_desktop");
    let ac0 = ac_only_dir.join("AC0");
    fs::create_dir_all(&ac0)?;
    fs::write(ac0.join("type"), "Mains\n")?;
    fs::write(ac0.join("online"), "1\n")?;
    let mouse_bat = ac_only_dir.join("BAT_hidpp_0");
    fs::create_dir_all(&mouse_bat)?;
    fs::write(mouse_bat.join("scope"), "Device\n")?;
    fs::write(mouse_bat.join("capacity"), "55\n")?;

    let ac_status = SystemHostDeviceBridge::probe_os_device_status_from_sysfs(&ac_only_dir);
    assert_eq!(
        ac_status.battery_percent, None,
        "AC desktop without BAT* must never fabricate 85% or 100%"
    );
    assert_eq!(ac_status.battery_level_percent, None);
    assert_eq!(ac_status.power_source, DevicePowerSource::AcMains);
    assert_eq!(ac_status.charging_status, BatteryChargingStatus::NoBattery);
    assert!(ac_status.is_charging);
    assert_eq!(ac_status.battery_temperature_celsius, None);
    assert_eq!(ac_status.battery_current_microamps, None);

    let ac_routing = DeviceStatusPolicy::select_autonomous_model(&ac_status, MODEL_ID_EDGE0_35B);
    if ac_status.thermal_state < flm_agent::ThermalState::Serious {
        assert!(!ac_routing.downgraded);
        assert_eq!(ac_routing.selected_model, MODEL_ID_EDGE0_35B);
    }

    // 2. Empty and nonexistent sysfs directories -> None + NoBattery.
    let empty_dir = temp.path().join("empty_sysfs");
    fs::create_dir_all(&empty_dir)?;
    let empty_status = SystemHostDeviceBridge::probe_os_device_status_from_sysfs(&empty_dir);
    assert_eq!(empty_status.battery_percent, None);
    assert_eq!(empty_status.battery_level_percent, None);
    assert_eq!(empty_status.power_source, DevicePowerSource::NoBattery);
    assert_eq!(
        empty_status.charging_status,
        BatteryChargingStatus::NoBattery
    );
    assert!(!empty_status.is_charging);

    let missing_status =
        SystemHostDeviceBridge::probe_os_device_status_from_sysfs(&temp.path().join("absent"));
    assert_eq!(missing_status.battery_percent, None);
    assert_eq!(missing_status.power_source, DevicePowerSource::NoBattery);

    let bridge = Arc::new(SystemHostDeviceBridge::new_isolated());
    bridge.set_device_status(ac_status);
    let bridge_clone = Arc::clone(&bridge);
    let bridge_dyn: Arc<dyn HostDeviceBridge> = bridge_clone;
    let tool = DeviceStatusTool::new(bridge_dyn);
    let empty_args = serde_json::Value::Object(serde_json::Map::new());
    let wire = tool.execute(&empty_args).await?;
    assert!(wire["battery_percent"].is_null());
    assert!(wire["battery_level_percent"].is_null());
    assert_eq!(wire["power_source"], "ac_mains");
    assert_eq!(wire["charging_status"], "no_battery");
    let probed = bridge.probe_device_status()?;
    assert_eq!(probed.battery_percent, None);

    // 3. Laptop with BAT0 discharging at 63%, 31.5 C, -450000 uA -> reads real sysfs attributes.
    let laptop_discharging = temp.path().join("laptop_discharging");
    let bat0 = laptop_discharging.join("BAT0");
    fs::create_dir_all(&bat0)?;
    fs::write(bat0.join("capacity"), "63\n")?;
    fs::write(bat0.join("status"), "Discharging\n")?;
    fs::write(bat0.join("temp"), "315\n")?;
    fs::write(bat0.join("current_now"), "-450000\n")?;

    let bat_status = SystemHostDeviceBridge::probe_os_device_status_from_sysfs(&laptop_discharging);
    assert_eq!(bat_status.battery_percent, Some(63));
    assert_eq!(bat_status.battery_level_percent, Some(63));
    assert_eq!(bat_status.power_source, DevicePowerSource::Battery);
    assert_eq!(
        bat_status.charging_status,
        BatteryChargingStatus::Discharging
    );
    assert!(!bat_status.is_charging);
    assert_eq!(bat_status.battery_temperature_celsius, Some(31.5));
    assert_eq!(bat_status.battery_current_microamps, Some(-450_000));

    // 4. Laptop with BAT1 charging at 100% -> Full + Battery.
    let laptop_full = temp.path().join("laptop_full");
    let bat1 = laptop_full.join("BAT1");
    fs::create_dir_all(&bat1)?;
    fs::write(bat1.join("capacity"), "105\n")?;
    fs::write(bat1.join("status"), "Charging\n")?;

    let full_status = SystemHostDeviceBridge::probe_os_device_status_from_sysfs(&laptop_full);
    assert_eq!(full_status.battery_percent, Some(100));
    assert_eq!(full_status.battery_level_percent, Some(100));
    assert_eq!(full_status.power_source, DevicePowerSource::Battery);
    assert_eq!(full_status.charging_status, BatteryChargingStatus::Full);
    assert!(full_status.is_charging);
    Ok(())
}
