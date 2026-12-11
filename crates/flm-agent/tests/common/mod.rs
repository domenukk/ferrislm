#![forbid(unsafe_code)]
//! Shared integration-test helper bridge for `HostDeviceBridge` tests (`L80.B.6`).

use std::sync::Mutex;

use flm_agent::{
    durable::{AsyncHandle, IntentId},
    inbox::{AgentInbox, IdleAwaitingInbox},
    tools::{
        device::{
            BatteryChargingStatus, CalendarEventDto, CalendarQueryRequest, ContactEntryDto,
            ContactsSearchRequest, CreateCalendarEventRequest, DeviceBridgeError, DeviceInfoDto,
            DeviceLocationDto, DeviceStatusDto, ExternalIntentSpec, HostDeviceBridge,
            ImageSourceSpec, IntentExecutionResult, MotionActivityState,
            OCR_ENGINE_APPLE_VISION_ANE, OcrBoundingBox, OcrExtractionResult, OcrTextBlock,
            TOOL_NAME_CALENDAR_CREATE, TOOL_NAME_CALENDAR_QUERY, TOOL_NAME_DEVICE_INFO,
            TOOL_NAME_DEVICE_STATUS, ThermalState,
        },
        schedule::{NonEmptyVec, UnixTimestampMs, WakePolicy, manage::MAX_UNSUPERVISED_PARK_MS},
    },
};

/// Test-only in-memory [`HostDeviceBridge`] fixture used exclusively by `crates/flm-agent/tests/`.
#[derive(Debug)]
pub(crate) struct TestDeviceBridge {
    events: Mutex<Vec<CalendarEventDto>>,
    contacts: Vec<ContactEntryDto>,
    location: DeviceLocationDto,
    status: Mutex<DeviceStatusDto>,
    info: Mutex<DeviceInfoDto>,
    ocr_result: OcrExtractionResult,
    intent_seq: std::sync::atomic::AtomicU64,
    inbox_binding: Option<(AgentInbox, String)>,
}

impl Default for TestDeviceBridge {
    fn default() -> Self {
        Self::new()
    }
}

// NOLINT: shared test helper across multiple integration test binaries
#[expect(
    dead_code,
    reason = "shared test helper across multiple integration test binaries"
)]
impl TestDeviceBridge {
    #[must_use]
    pub(crate) fn new() -> Self {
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

    #[must_use]
    pub(crate) fn with_inbox(mut self, inbox: AgentInbox, owner_run_id: impl Into<String>) -> Self {
        self.inbox_binding = Some((inbox, owner_run_id.into()));
        self
    }

    #[must_use]
    pub(crate) fn with_info(self, info: DeviceInfoDto) -> Self {
        self.set_info(info);
        self
    }

    pub(crate) fn set_info(&self, info: DeviceInfoDto) {
        match self.info.lock() {
            Ok(mut guard) => *guard = info,
            Err(poisoned) => *poisoned.into_inner() = info,
        }
    }

    #[must_use]
    pub(crate) fn with_status(self, status: DeviceStatusDto) -> Self {
        self.set_status(status);
        self
    }

    #[must_use]
    pub(crate) fn with_location(mut self, location: DeviceLocationDto) -> Self {
        self.location = location;
        self
    }

    pub(crate) fn set_status(&self, status: DeviceStatusDto) {
        match self.status.lock() {
            Ok(mut guard) => *guard = status,
            Err(poisoned) => *poisoned.into_inner() = status,
        }
    }

    pub(crate) fn complete_external_intent(
        &self,
        intent_id: IntentId,
        resolved_handler: impl Into<String>,
        result_payload: impl Into<String>,
        cancelled: bool,
    ) {
        if let Some((ref inbox, ref owner_run_id)) = self.inbox_binding {
            let now_ms = UnixTimestampMs::now().as_u64();
            let msg_id = inbox.deliver_intent_result(
                owner_run_id,
                intent_id,
                resolved_handler,
                result_payload,
                cancelled,
                now_ms,
            );
            assert_ne!(msg_id, "");
        }
    }
}

impl HostDeviceBridge for TestDeviceBridge {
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
        let intent_id = IntentId::from_seq(seq);
        if let Some((ref inbox, ref owner_run_id)) = self.inbox_binding {
            let now_ms = UnixTimestampMs::now().as_u64();
            inbox.set_idle_awaiting(IdleAwaitingInbox {
                run_id: owner_run_id.clone(),
                pending_task_ids: Vec::new(),
                armed_timer_ids: Vec::new(),
                pending_handles: NonEmptyVec::singleton(AsyncHandle::Intent(intent_id)),
                wake_policy: WakePolicy::Any,
                next_check_in_at_ms: now_ms.saturating_add(MAX_UNSUPERVISED_PARK_MS),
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
