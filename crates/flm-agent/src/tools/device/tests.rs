use std::sync::{Arc, Mutex};

use super::*;

/// In-memory test implementation of [`HostDeviceBridge`].
#[derive(Debug)]
pub struct SampleDeviceBridge {
    events: Mutex<Vec<CalendarEventDto>>,
    contacts: Vec<ContactEntryDto>,
    location: DeviceLocationDto,
    status: Mutex<DeviceStatusDto>,
    info: Mutex<DeviceInfoDto>,
    ocr_result: OcrExtractionResult,
    intent_seq: std::sync::atomic::AtomicU64,
    inbox_binding: Option<(crate::inbox::AgentInbox, String)>,
}

impl Default for SampleDeviceBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl SampleDeviceBridge {
    /// Creates a new in-memory [`SampleDeviceBridge`] with fixture data for testing.
    #[must_use]
    pub fn new() -> Self {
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
                power_source: DevicePowerSource::Battery,
                is_charging: true,
                charging_status: BatteryChargingStatus::Charging,
                thermal_state: ThermalState::Nominal,
                available_ram_bytes: 8_589_934_592,
                ..DeviceStatusDto::default_nominal()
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
                engine_name: OCR_ENGINE_APPLE_VISION_ANE.to_owned(),
                latency_ms: 18,
            },
            intent_seq: std::sync::atomic::AtomicU64::new(0),
            inbox_binding: None,
        }
    }
}

impl HostDeviceBridge for SampleDeviceBridge {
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
        let item = {
            let mut guard =
                self.events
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
            item
        };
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
        let seq = self
            .intent_seq
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            .saturating_add(1);
        let intent_id = crate::durable::IntentId::from_seq(seq);
        if let Some((ref inbox, ref owner_run_id)) = self.inbox_binding {
            let now_ms = crate::tools::schedule::UnixTimestampMs::now().as_u64();
            inbox.set_idle_awaiting(crate::inbox::IdleAwaitingInbox {
                run_id: owner_run_id.clone(),
                pending_task_ids: Vec::new(),
                armed_timer_ids: Vec::new(),
                pending_handles: crate::tools::schedule::NonEmptyVec::singleton(
                    crate::durable::AsyncHandle::Intent(intent_id),
                ),
                wake_policy: crate::tools::schedule::WakePolicy::Any,
                next_check_in_at_ms: now_ms
                    .saturating_add(crate::tools::schedule::manage::MAX_UNSUPERVISED_PARK_MS),
                radix_kv_snapshot_id: None,
                entered_idle_at_ms: now_ms,
            });
        }
        Ok(IntentExecutionResult {
            intent_id: Some(intent_id),
            launched: true,
            resolved_handler: intent.target_uri.clone(),
            requires_user_confirmation: true,
        })
    }
}

#[cfg(test)]
type MockDeviceBridge = SampleDeviceBridge;

#[test]
fn test_thermal_and_battery_adaptive_routing() {
    // 1. Nominal thermal + 80% battery -> preserves requested `edge0-35b`
    let nominal_status = DeviceStatusDto {
        battery_percent: Some(80),
        battery_level_percent: Some(80),
        power_source: DevicePowerSource::Battery,
        is_charging: false,
        thermal_state: ThermalState::Nominal,
        available_ram_bytes: 16 * 1024 * 1024 * 1024,
        ..Default::default()
    };
    let decision_nominal =
        DeviceStatusPolicy::select_autonomous_model(&nominal_status, MODEL_ID_EDGE0_35B);
    assert_eq!(decision_nominal.selected_model, MODEL_ID_EDGE0_35B);
    assert!(!decision_nominal.downgraded);
    assert!(!decision_nominal.pause_speculative_prefetch);
    assert_eq!(decision_nominal.status_badge, None);

    // 2. Unplugged with low battery (15% < 20%) -> downgrades `edge0-35b` to `edge0-8b`
    let low_battery_status = DeviceStatusDto {
        battery_percent: Some(15),
        battery_level_percent: Some(15),
        power_source: DevicePowerSource::Battery,
        is_charging: false,
        thermal_state: ThermalState::Nominal,
        available_ram_bytes: 16 * 1024 * 1024 * 1024,
        ..Default::default()
    };
    let decision_low_batt =
        DeviceStatusPolicy::select_autonomous_model(&low_battery_status, MODEL_ID_EDGE0_35B);
    assert_eq!(decision_low_batt.selected_model, MODEL_ID_EDGE0_8B);
    assert!(decision_low_batt.downgraded);
    assert!(decision_low_batt.pause_speculative_prefetch);
    assert_eq!(
        decision_low_batt.status_badge,
        Some(BATTERY_SAVER_STATUS_BADGE)
    );

    // 3. Charging at 15% with Nominal thermal -> does NOT downgrade
    let charging_low_batt = DeviceStatusDto {
        battery_percent: Some(15),
        battery_level_percent: Some(15),
        power_source: DevicePowerSource::Battery,
        is_charging: true,
        thermal_state: ThermalState::Fair,
        available_ram_bytes: 16 * 1024 * 1024 * 1024,
        ..Default::default()
    };
    let decision_charging =
        DeviceStatusPolicy::select_autonomous_model(&charging_low_batt, MODEL_ID_EDGE0_35B);
    assert_eq!(decision_charging.selected_model, MODEL_ID_EDGE0_35B);
    assert!(!decision_charging.downgraded);

    // 4. Thermal state Serious (even while charging at 100%) -> downgrades `edge0-35b` to `edge0-8b`
    let serious_thermal = DeviceStatusDto {
        battery_percent: Some(100),
        battery_level_percent: Some(100),
        power_source: DevicePowerSource::Battery,
        is_charging: true,
        thermal_state: ThermalState::Serious,
        available_ram_bytes: 16 * 1024 * 1024 * 1024,
        ..Default::default()
    };
    let decision_thermal =
        DeviceStatusPolicy::select_autonomous_model(&serious_thermal, MODEL_ID_EDGE0_35B);
    assert_eq!(decision_thermal.selected_model, MODEL_ID_EDGE0_8B);
    assert!(decision_thermal.downgraded);
    assert!(decision_thermal.pause_speculative_prefetch);
    assert_eq!(
        decision_thermal.status_badge,
        Some(BATTERY_SAVER_STATUS_BADGE)
    );
}

#[test]
fn test_hands_free_motion_aware_auto_tts() {
    // Driving and Walking activate auto-TTS under WhenInputWasStt
    assert!(should_auto_enable_tts(
        MotionActivityState::Driving,
        TtsResponseMode::WhenInputWasStt
    ));
    assert!(should_auto_enable_tts(
        MotionActivityState::Walking,
        TtsResponseMode::WhenInputWasStt
    ));
    // Stationary and Unknown do not auto-enable TTS without STT
    assert!(!should_auto_enable_tts(
        MotionActivityState::Stationary,
        TtsResponseMode::WhenInputWasStt
    ));
    assert!(!should_auto_enable_tts(
        MotionActivityState::Unknown,
        TtsResponseMode::WhenInputWasStt
    ));
    // AlwaysDisabled overrides Driving/Walking
    assert!(!should_auto_enable_tts(
        MotionActivityState::Driving,
        TtsResponseMode::AlwaysDisabled
    ));
    // AlwaysEnabled enables even when Stationary
    assert!(should_auto_enable_tts(
        MotionActivityState::Stationary,
        TtsResponseMode::AlwaysEnabled
    ));
}

#[test]
fn test_media_ocr_tool_and_mock_device_bridge() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(MockDeviceBridge::new());
    let ocr_tool = MediaOcrTool::new(Arc::clone(&bridge));
    let req_spec = ImageSourceSpec {
        path_or_uri: "mock://receipt_sample.jpg".to_owned(),
        language_hint: Some("en-US".to_owned()),
    };
    let args_val =
        serde_json::to_value(&req_spec).expect("ImageSourceSpec serialization must succeed");
    let output_val = ocr_tool
        .execute_sync(&args_val)
        .expect("media_ocr tool execution must succeed");
    let extracted: OcrExtractionResult =
        serde_json::from_value(output_val).expect("OcrExtractionResult must deserialize");
    assert_eq!(extracted.engine_name, OCR_ENGINE_APPLE_VISION_ANE);
    assert_eq!(extracted.blocks.len(), 2);
    assert!(extracted.text.contains("Total CHF 9.00"));
}
