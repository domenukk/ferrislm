// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `HostDeviceBridge` FFI registration, `ChatApp` tool availability,
//! and live `DeviceStatusPolicy` routing / auto-TTS evaluation.
#![cfg(test)]

use std::{
    error::Error,
    sync::{Arc, Mutex},
};

use flm_agent::{
    tools::device::{
        BATTERY_SAVER_STATUS_BADGE, BatteryChargingStatus, CalendarEventDto, CalendarQueryRequest,
        ContactEntryDto, ContactsSearchRequest, CreateCalendarEventRequest, DeviceBridgeError,
        DeviceInfoDto, DeviceLocationDto, DeviceLocationRequest, DeviceStatusDto,
        ExternalIntentSpec, HostDeviceBridge, ImageSourceSpec, IntentExecutionResult,
        MODEL_ID_EDGE0_8B, MODEL_ID_EDGE0_35B, MotionActivityState, OcrBoundingBox,
        OcrExtractionResult, OcrTextBlock, TOOL_NAME_CALENDAR_CREATE, TOOL_NAME_CALENDAR_QUERY,
        TOOL_NAME_CONTACTS_SEARCH, TOOL_NAME_DEVICE_INFO, TOOL_NAME_DEVICE_LOCATION,
        TOOL_NAME_DEVICE_STATUS, TOOL_NAME_EXTERNAL_INTENT, TOOL_NAME_HEALTH_SUMMARY,
        TOOL_NAME_MEDIA_OCR, ThermalState,
    },
    types::ToolName,
};
use flm_ffi::{
    AppConfig, FfiHostDeviceBridge, active_device_routing, evaluate_turn_device_policy, get_app,
    init_app, is_auto_tts_enabled, register_ffi_host_device_bridge, register_host_device_bridge,
    reset_app,
};

#[derive(Debug)]
struct MockDeviceBridge {
    events: Mutex<Vec<CalendarEventDto>>,
    contacts: Vec<ContactEntryDto>,
    location: DeviceLocationDto,
    status: Mutex<DeviceStatusDto>,
    info: Mutex<DeviceInfoDto>,
    ocr_result: OcrExtractionResult,
}

impl Default for MockDeviceBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl MockDeviceBridge {
    fn new() -> Self {
        Self {
            events: Mutex::new(vec![CalendarEventDto {
                event_id: "evt-1".to_owned(),
                title: "Edge AI Architecture Sync".to_owned(),
                start_time_iso: "2026-09-20T09:00:00Z".to_owned(),
                end_time_iso: "2026-09-20T09:30:00Z".to_owned(),
                location: Some("Room 3B / Meet".to_owned()),
                attendees: vec!["alex@example.com".to_owned()],
                notes: Some("Review L65 HostDeviceBridge".to_owned()),
            }]),
            contacts: vec![ContactEntryDto {
                contact_id: "cnt-1".to_owned(),
                display_name: "Sarah Connor".to_owned(),
                emails: vec!["sarah@example.com".to_owned()],
                phones: vec!["+41441234567".to_owned()],
                organization: Some("ferrisLM Labs".to_owned()),
                birthday: Some("1985-11-12".to_owned()),
            }],
            location: DeviceLocationDto {
                latitude_deg: 47.3769,
                longitude_deg: 8.5417,
                altitude_m: Some(408.0),
                accuracy_m: Some(5.0),
                street_address: Some("Bahnhofstrasse 1".to_owned()),
                city: Some("Zurich".to_owned()),
                postal_code: Some("8001".to_owned()),
                country: Some("Switzerland".to_owned()),
                timezone: Some("Europe/Zurich".to_owned()),
                motion_state: MotionActivityState::Walking,
                headphones_connected: true,
            },
            status: Mutex::new(DeviceStatusDto {
                battery_percent: Some(85),
                battery_level_percent: Some(85),
                power_source: flm_agent::DevicePowerSource::Battery,
                is_charging: true,
                charging_status: BatteryChargingStatus::Charging,
                thermal_state: ThermalState::Nominal,
                available_ram_bytes: 8_589_934_592,
                ..Default::default()
            }),
            info: Mutex::new(DeviceInfoDto::default_desktop()),
            ocr_result: OcrExtractionResult {
                text: "2x EspressoCHF 9.00\nTotal CHF 9.00".to_owned(),
                blocks: vec![
                    OcrTextBlock {
                        text: "2x Espresso CHF 9.00".to_owned(),
                        confidence: 0.99,
                        bounding_box: OcrBoundingBox {
                            x: 0.1,
                            y: 0.2,
                            width: 0.8,
                            height: 0.1,
                        },
                    },
                    OcrTextBlock {
                        text: "Total CHF 9.00".to_owned(),
                        confidence: 0.98,
                        bounding_box: OcrBoundingBox {
                            x: 0.1,
                            y: 0.35,
                            width: 0.8,
                            height: 0.1,
                        },
                    },
                ],
                engine_name: "apple_vision_ane".to_owned(),
                latency_ms: 18,
            },
        }
    }

    fn with_location(mut self, location: DeviceLocationDto) -> Self {
        self.location = location;
        self
    }

    fn set_status(&self, status: DeviceStatusDto) {
        match self.status.lock() {
            Ok(mut guard) => *guard = status,
            Err(poisoned) => *poisoned.into_inner() = status,
        }
    }
}

impl HostDeviceBridge for MockDeviceBridge {
    fn query_calendar(
        &self,
        _req: &CalendarQueryRequest,
    ) -> Result<Vec<CalendarEventDto>, DeviceBridgeError> {
        let guard = self
            .events
            .lock()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_CALENDAR_QUERY.to_owned(),
                reason: format!("mutex poisoned: {err}"),
            })?;
        Ok(guard.clone())
    }

    fn create_calendar_event(
        &self,
        req: &CreateCalendarEventRequest,
    ) -> Result<CalendarEventDto, DeviceBridgeError> {
        let mut guard = self
            .events
            .lock()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_CALENDAR_CREATE.to_owned(),
                reason: format!("mutex poisoned: {err}"),
            })?;
        let item = CalendarEventDto {
            event_id: format!("evt-{}", guard.len() + 1),
            title: req.title.clone(),
            start_time_iso: req.start_time_iso.clone(),
            end_time_iso: req.end_time_iso.clone(),
            location: req.location.clone(),
            attendees: req.attendees.clone(),
            notes: req.notes.clone(),
        };
        guard.push(item.clone());
        drop(guard);
        Ok(item)
    }

    fn search_contacts(
        &self,
        req: &ContactsSearchRequest,
    ) -> Result<Vec<ContactEntryDto>, DeviceBridgeError> {
        let q = req.query.to_ascii_lowercase();
        Ok(self
            .contacts
            .iter()
            .filter(|c| c.display_name.to_ascii_lowercase().contains(&q))
            .cloned()
            .collect())
    }

    fn query_location_and_motion(
        &self,
        _include_reverse_geocode: bool,
    ) -> Result<DeviceLocationDto, DeviceBridgeError> {
        Ok(self.location.clone())
    }

    fn extract_ocr_text(
        &self,
        _image_source: &ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError> {
        Ok(self.ocr_result.clone())
    }

    fn probe_device_info(&self) -> Result<DeviceInfoDto, DeviceBridgeError> {
        let guard = self
            .info
            .lock()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_DEVICE_INFO.to_owned(),
                reason: format!("info mutex poisoned: {err}"),
            })?;
        Ok(guard.clone())
    }

    fn probe_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError> {
        let guard = self
            .status
            .lock()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_DEVICE_STATUS.to_owned(),
                reason: format!("mutex poisoned: {err}"),
            })?;
        Ok(guard.clone())
    }

    fn launch_external_intent(
        &self,
        intent: &ExternalIntentSpec,
    ) -> Result<IntentExecutionResult, DeviceBridgeError> {
        Ok(IntentExecutionResult {
            intent_id: None,
            launched: true,
            resolved_handler: intent.target_uri.clone(),
            requires_user_confirmation: true,
        })
    }
}

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn create_test_config(temp_dir: &tempfile::TempDir) -> AppConfig {
    AppConfig {
        store_dir: temp_dir.path().to_string_lossy().to_string(),
        models_dir: None,
        max_conversations: Some(50),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(2048),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    }
}

#[tokio::test]
async fn test_host_device_bridge_registration_and_all_tools() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    init_app(create_test_config(&temp_dir)).await?;

    let mock_bridge = Arc::new(MockDeviceBridge::new());
    register_host_device_bridge(mock_bridge.clone())?;

    let app = get_app()?;
    let tools = app.tools();

    // 1. Verify all 8 device tools are registered in ToolRegistry
    let expected_tools = [
        TOOL_NAME_CALENDAR_QUERY,
        TOOL_NAME_CALENDAR_CREATE,
        TOOL_NAME_CONTACTS_SEARCH,
        TOOL_NAME_DEVICE_LOCATION,
        TOOL_NAME_DEVICE_STATUS,
        TOOL_NAME_MEDIA_OCR,
        TOOL_NAME_EXTERNAL_INTENT,
        TOOL_NAME_HEALTH_SUMMARY,
    ];

    for name in &expected_tools {
        assert!(
            tools.contains(&ToolName::new(*name)),
            "Tool '{name}' must be registered in ToolRegistry"
        );
    }

    // 2. Execute media_ocr tool
    let ocr_tool = tools
        .get(&ToolName::new(TOOL_NAME_MEDIA_OCR))
        .ok_or("media_ocr tool missing")?;
    let ocr_req = ImageSourceSpec {
        path_or_uri: "mock://receipt_sample.jpg".to_owned(),
        language_hint: Some("en-US".to_owned()),
    };
    let ocr_out = ocr_tool.execute_sync(&serde_json::to_value(&ocr_req)?)?;
    let extracted: OcrExtractionResult = serde_json::from_value(ocr_out)?;
    assert!(extracted.text.contains("Total CHF 9.00"));
    assert_eq!(extracted.blocks.len(), 2);

    // 3. Execute device_status tool
    let status_tool = tools
        .get(&ToolName::new(TOOL_NAME_DEVICE_STATUS))
        .ok_or("device_status tool missing")?;
    let status_out = status_tool.execute_sync(&serde_json::json!({}))?;
    let status: DeviceStatusDto = serde_json::from_value(status_out)?;
    assert_eq!(status.battery_percent, Some(85));
    assert!(status.is_charging);
    assert_eq!(status.thermal_state, ThermalState::Nominal);

    // 4. Execute calendar_query tool
    let cal_tool = tools
        .get(&ToolName::new(TOOL_NAME_CALENDAR_QUERY))
        .ok_or("calendar_query tool missing")?;
    let cal_req = CalendarQueryRequest {
        start_time_iso: "2026-09-20T00:00:00Z".to_owned(),
        end_time_iso: "2026-09-20T23:59:59Z".to_owned(),
        calendar_name: None,
        search_query: Some("Sync".to_owned()),
        limit: Some(5),
    };
    let cal_out = cal_tool.execute_sync(&serde_json::to_value(&cal_req)?)?;
    let events: Vec<CalendarEventDto> = serde_json::from_value(cal_out)?;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].title, "Edge AI Architecture Sync");

    // 5. Execute contacts_search tool
    let contacts_tool = tools
        .get(&ToolName::new(TOOL_NAME_CONTACTS_SEARCH))
        .ok_or("contacts_search tool missing")?;
    let contacts_req = ContactsSearchRequest {
        query: "Sarah".to_owned(),
        organization: None,
        limit: Some(5),
    };
    let contacts_out = contacts_tool.execute_sync(&serde_json::to_value(&contacts_req)?)?;
    let contacts: Vec<ContactEntryDto> = serde_json::from_value(contacts_out)?;
    assert_eq!(contacts.len(), 1);
    assert_eq!(contacts[0].display_name, "Sarah Connor");

    // 6. Execute device_location tool
    let loc_tool = tools
        .get(&ToolName::new(TOOL_NAME_DEVICE_LOCATION))
        .ok_or("device_location tool missing")?;
    let loc_req = DeviceLocationRequest {
        include_reverse_geocode: Some(true),
    };
    let loc_out = loc_tool.execute_sync(&serde_json::to_value(&loc_req)?)?;
    let loc: DeviceLocationDto = serde_json::from_value(loc_out)?;
    assert_eq!(loc.city.as_deref(), Some("Zurich"));
    assert_eq!(loc.motion_state, MotionActivityState::Walking);

    // 7. Verify FfiHostDeviceBridge wrapper registration
    let ffi_bridge = FfiHostDeviceBridge::new(mock_bridge);
    register_ffi_host_device_bridge(ffi_bridge)?;

    Ok(())
}

#[tokio::test]
async fn test_device_policy_routing_and_motion_auto_tts() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    init_app(create_test_config(&temp_dir)).await?;

    let mock_bridge = Arc::new(MockDeviceBridge::new());
    register_host_device_bridge(mock_bridge.clone())?;

    // 1. Nominal state: 85% battery, charging, Nominal thermal
    // Requested: `edge0-35b` -> Preserved, no downgrade, auto_tts = true (Walking)
    let eval_nominal = evaluate_turn_device_policy(MODEL_ID_EDGE0_35B)?
        .ok_or("evaluation should be Some when bridge registered")?;
    assert_eq!(eval_nominal.routing.selected_model, MODEL_ID_EDGE0_35B);
    assert!(!eval_nominal.routing.downgraded);
    assert!(!eval_nominal.routing.pause_speculative_prefetch);
    assert_eq!(eval_nominal.routing.status_badge, None);
    assert_eq!(eval_nominal.motion_state, MotionActivityState::Walking);
    assert!(eval_nominal.auto_tts_enabled);
    assert!(is_auto_tts_enabled()?);
    assert_eq!(active_device_routing()?, Some(eval_nominal.routing));

    // 2. Low battery unplugged (15% <= 20%, is_charging = false)
    // Requested: `edge0-35b` -> Downgraded to `edge0-8b` with battery saver badge
    mock_bridge.set_status(DeviceStatusDto {
        battery_percent: Some(15),
        battery_level_percent: Some(15),
        power_source: flm_agent::DevicePowerSource::Battery,
        is_charging: false,
        thermal_state: ThermalState::Nominal,
        available_ram_bytes: 8 * 1024 * 1024 * 1024,
        ..Default::default()
    });
    let eval_low_battery =
        evaluate_turn_device_policy(MODEL_ID_EDGE0_35B)?.ok_or("evaluation should be Some")?;
    assert_eq!(eval_low_battery.routing.selected_model, MODEL_ID_EDGE0_8B);
    assert!(eval_low_battery.routing.downgraded);
    assert!(eval_low_battery.routing.pause_speculative_prefetch);
    assert_eq!(
        eval_low_battery.routing.status_badge,
        Some(BATTERY_SAVER_STATUS_BADGE)
    );

    // 3. Serious thermal state (even if charging at 100%)
    // Requested: `edge0-35b` -> Downgraded to `edge0-8b` with battery saver badge
    mock_bridge.set_status(DeviceStatusDto {
        battery_percent: Some(100),
        battery_level_percent: Some(100),
        power_source: flm_agent::DevicePowerSource::Battery,
        is_charging: true,
        thermal_state: ThermalState::Serious,
        available_ram_bytes: 8 * 1024 * 1024 * 1024,
        ..Default::default()
    });
    let eval_serious_thermal =
        evaluate_turn_device_policy(MODEL_ID_EDGE0_35B)?.ok_or("evaluation should be Some")?;
    assert_eq!(
        eval_serious_thermal.routing.selected_model,
        MODEL_ID_EDGE0_8B
    );
    assert!(eval_serious_thermal.routing.downgraded);
    assert!(eval_serious_thermal.routing.pause_speculative_prefetch);
    assert_eq!(
        eval_serious_thermal.routing.status_badge,
        Some(BATTERY_SAVER_STATUS_BADGE)
    );

    // 4. Motion state Stationary -> should_auto_enable_tts is false under default WhenInputWasStt
    let stationary_bridge: Arc<dyn HostDeviceBridge> =
        Arc::new(MockDeviceBridge::new().with_location(DeviceLocationDto {
            latitude_deg: 47.3769,
            longitude_deg: 8.5417,
            altitude_m: None,
            accuracy_m: None,
            street_address: None,
            city: None,
            postal_code: None,
            country: None,
            timezone: None,
            motion_state: MotionActivityState::Stationary,
            headphones_connected: false,
        }));
    register_host_device_bridge(stationary_bridge)?;

    let eval_stationary =
        evaluate_turn_device_policy(MODEL_ID_EDGE0_35B)?.ok_or("evaluation should be Some")?;
    assert_eq!(
        eval_stationary.motion_state,
        MotionActivityState::Stationary
    );
    assert!(!eval_stationary.auto_tts_enabled);
    assert!(!is_auto_tts_enabled()?);

    Ok(())
}
