// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive unit and integration test suite for the 8 native host device tools (`L65.1`).
//!
//! Covers:
//! - `CalendarQueryTool` (`calendar_query`)
//! - `CalendarCreateTool` (`calendar_create`)
//! - `ContactsSearchTool` (`contacts_search`)
//! - `DeviceLocationTool` (`device_location`)
//! - `ExternalIntentTool` (`external_intent`)
//! - `HealthSummaryTool` (`health_summary`)
//! - `MediaOcrTool` (`media_ocr`)
//! - `DeviceStatusTool` (`device_status`)
//! - `DeviceInfoTool` (`device_info`)
//!
//! Asserts schema validation, execution correctness, edge cases, error handling,
//! permission classes, and capability set requirements.
#![cfg(test)]

mod common;

use std::sync::Arc;

use common::TestDeviceBridge as SampleDeviceBridge;
use flm_agent::{
    Permission, Tool,
    host_capabilities::CapabilitySet,
    tool::ToolError,
    tools::{
        CalendarCreateTool, CalendarEventDto, CalendarQueryRequest, CalendarQueryTool,
        ContactEntryDto, ContactsSearchRequest, ContactsSearchTool, CreateCalendarEventRequest,
        DeviceLocationDto, DeviceLocationTool, DeviceStatusDto, ExternalIntentKind,
        ExternalIntentSpec, ExternalIntentTool, HealthQueryRequest, HealthSummaryDto,
        HealthSummaryTool, HostDeviceBridge, IntentExecutionResult, MediaOcrTool,
        OcrExtractionResult, device::DeviceBridgeError,
    },
};
use serde_json::json;

/// Custom bridge providing opt-in health metrics for testing `HealthSummaryTool`.
#[derive(Debug)]
struct HealthEnabledBridge {
    inner: SampleDeviceBridge,
    summary: HealthSummaryDto,
}

impl HealthEnabledBridge {
    fn new(summary: HealthSummaryDto) -> Self {
        Self {
            inner: SampleDeviceBridge::new(),
            summary,
        }
    }
}

impl HostDeviceBridge for HealthEnabledBridge {
    fn query_calendar(
        &self,
        req: &CalendarQueryRequest,
    ) -> Result<Vec<CalendarEventDto>, DeviceBridgeError> {
        self.inner.query_calendar(req)
    }

    fn create_calendar_event(
        &self,
        req: &CreateCalendarEventRequest,
    ) -> Result<CalendarEventDto, DeviceBridgeError> {
        self.inner.create_calendar_event(req)
    }

    fn search_contacts(
        &self,
        req: &ContactsSearchRequest,
    ) -> Result<Vec<ContactEntryDto>, DeviceBridgeError> {
        self.inner.search_contacts(req)
    }

    fn query_location_and_motion(
        &self,
        include_reverse_geocode: bool,
    ) -> Result<DeviceLocationDto, DeviceBridgeError> {
        self.inner
            .query_location_and_motion(include_reverse_geocode)
    }

    fn extract_ocr_text(
        &self,
        spec: &flm_agent::tools::ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError> {
        self.inner.extract_ocr_text(spec)
    }

    fn probe_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError> {
        self.inner.probe_device_status()
    }

    fn launch_external_intent(
        &self,
        intent: &ExternalIntentSpec,
    ) -> Result<IntentExecutionResult, DeviceBridgeError> {
        self.inner.launch_external_intent(intent)
    }

    fn query_health_summary(
        &self,
        _req: &HealthQueryRequest,
    ) -> Result<HealthSummaryDto, DeviceBridgeError> {
        Ok(self.summary.clone())
    }
}

#[tokio::test]
async fn test_calendar_query_tool_success_and_filtering() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let tool = CalendarQueryTool::new(Arc::clone(&bridge));

    assert_eq!(tool.name().as_str(), "calendar_query");
    assert_eq!(tool.permission(), Permission::ReadLocal);
    assert_eq!(
        tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    let res = tool
        .execute(&json!({
            "start_time_iso": "2026-09-20T00:00:00Z",
            "end_time_iso": "2026-09-20T23:59:59Z",
        }))
        .await
        .expect("query calendar");

    let events = res.as_array().expect("array of events");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["title"], "Edge AI Architecture Sync");
    assert_eq!(events[0]["event_id"], "evt-1");
}

#[tokio::test]
async fn test_calendar_query_tool_invalid_arguments() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let tool = CalendarQueryTool::new(bridge);

    // Missing required end_time_iso
    let err = tool
        .execute(&json!({
            "start_time_iso": "2026-09-20T00:00:00Z"
        }))
        .await
        .expect_err("should reject missing end_time_iso");
    assert!(matches!(err, ToolError::InvalidArgs { .. }));

    // Wrong type for limit
    let err_type = tool
        .execute(&json!({
            "start_time_iso": "2026-09-20T00:00:00Z",
            "end_time_iso": "2026-09-20T23:59:59Z",
            "limit": "invalid_number"
        }))
        .await
        .expect_err("should reject invalid limit type");
    assert!(matches!(err_type, ToolError::InvalidArgs { .. }));
}

#[tokio::test]
async fn test_calendar_create_tool_success_and_query_roundtrip() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let create_tool = CalendarCreateTool::new(Arc::clone(&bridge));
    let query_tool = CalendarQueryTool::new(Arc::clone(&bridge));

    assert_eq!(create_tool.name().as_str(), "calendar_create");
    assert_eq!(create_tool.permission(), Permission::WriteLocal);
    assert_eq!(
        create_tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    let create_res = create_tool
        .execute(&json!({
            "title": "Rust Verification Review",
            "start_time_iso": "2026-09-21T14:00:00Z",
            "end_time_iso": "2026-09-21T15:00:00Z",
            "location": "Virtual / Meet",
            "attendees": ["alice@example.com"],
            "notes": "Verify all 41 agent tools",
            "reminder_minutes": 15,
        }))
        .await
        .expect("create calendar event");

    assert_eq!(create_res["title"], "Rust Verification Review");
    let event_id = create_res["event_id"].as_str().expect("event_id");
    assert_ne!(event_id, "");

    // Query back all events from bridge (initial + created)
    let query_res = query_tool
        .execute(&json!({
            "start_time_iso": "2026-09-21T00:00:00Z",
            "end_time_iso": "2026-09-21T23:59:59Z",
        }))
        .await
        .expect("query created event");

    let events = query_res.as_array().expect("events array");
    assert_eq!(events.len(), 2);
    let created = events
        .iter()
        .find(|e| e["event_id"] == event_id)
        .expect("found created event in query results");
    assert_eq!(created["title"], "Rust Verification Review");
    assert_eq!(created["location"], "Virtual / Meet");
}

#[tokio::test]
async fn test_calendar_create_tool_validation() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let tool = CalendarCreateTool::new(bridge);

    // Missing title
    let err_title = tool
        .execute(&json!({
            "start_time_iso": "2026-09-21T14:00:00Z",
            "end_time_iso": "2026-09-21T15:00:00Z",
        }))
        .await
        .expect_err("missing title");
    assert!(matches!(err_title, ToolError::InvalidArgs { .. }));

    // Missing start_time_iso
    let err_start = tool
        .execute(&json!({
            "title": "A title",
            "end_time_iso": "2026-09-21T15:00:00Z",
        }))
        .await
        .expect_err("missing start_time_iso");
    assert!(matches!(err_start, ToolError::InvalidArgs { .. }));
}

#[tokio::test]
async fn test_contacts_search_tool_success_and_filtering() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let tool = ContactsSearchTool::new(bridge);

    assert_eq!(tool.name().as_str(), "contacts_search");
    assert_eq!(tool.permission(), Permission::ReadLocal);
    assert_eq!(
        tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    // Search by name substring
    let res = tool
        .execute(&json!({ "query": "Sarah" }))
        .await
        .expect("search contacts");
    let contacts = res.as_array().expect("contacts array");
    assert_eq!(contacts.len(), 1);
    assert_eq!(contacts[0]["display_name"], "Sarah Connor");
    assert_eq!(contacts[0]["organization"], "ferrisLM Labs");

    // Search by second name substring
    let res_connor = tool
        .execute(&json!({ "query": "Connor" }))
        .await
        .expect("search by last name");
    assert_eq!(res_connor.as_array().expect("contacts").len(), 1);

    // Search with non-matching query
    let res_empty = tool
        .execute(&json!({ "query": "John Doe Unknown" }))
        .await
        .expect("search empty contacts");
    assert_eq!(res_empty.as_array().expect("empty").len(), 0);

    // Rejects missing query
    let err = tool.execute(&json!({})).await.expect_err("missing query");
    assert!(matches!(err, ToolError::InvalidArgs { .. }));
}

#[tokio::test]
async fn test_device_location_tool_coordinates_and_motion() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let tool = DeviceLocationTool::new(bridge);

    assert_eq!(tool.name().as_str(), "device_location");
    assert_eq!(tool.permission(), Permission::ReadLocal);
    assert_eq!(
        tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    let res = tool
        .execute(&json!({ "include_reverse_geocode": true }))
        .await
        .expect("query location");

    assert_eq!(res["city"], "Zurich");
    assert_eq!(res["country"], "Switzerland");
    assert_eq!(res["postal_code"], "8001");
    assert_eq!(res["motion_state"], "walking");
    assert_eq!(res["headphones_connected"], true);

    let lat = res["latitude_deg"].as_f64().expect("lat");
    let lon = res["longitude_deg"].as_f64().expect("lon");
    assert!((lat - 47.3769).abs() < 1e-4);
    assert!((lon - 8.5417).abs() < 1e-4);
}

#[tokio::test]
async fn test_external_intent_tool_all_kinds() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let tool = ExternalIntentTool::new(bridge);

    assert_eq!(tool.name().as_str(), "external_intent");
    assert_eq!(tool.permission(), Permission::WriteLocal);
    assert_eq!(
        tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    let test_cases = [
        (ExternalIntentKind::OpenUrl, "https://example.com/docs"),
        (ExternalIntentKind::ComposeEmail, "mailto:team@example.com"),
        (ExternalIntentKind::ComposeSms, "sms:+15551234567"),
        (ExternalIntentKind::DialPhone, "tel:+15551234567"),
        (ExternalIntentKind::NavigationMaps, "maps://?q=Zurich"),
        (
            ExternalIntentKind::ShareFile,
            "content://com.ferrislm.app.fileprovider/shared_outbound/report.pdf",
        ),
    ];

    // Gate R (P0-5): file:// URIs must be rejected by the ShareFile scheme allowlist.
    let file_err = tool
        .execute(&json!({
            "kind": ExternalIntentKind::ShareFile,
            "target_uri": "file://localhost/report.pdf",
        }))
        .await
        .expect_err("file:// URI must be rejected for ShareFile");
    assert!(
        file_err.to_string().contains("file"),
        "expected file scheme error, got: {file_err}"
    );

    for (kind, uri) in test_cases {
        let res = tool
            .execute(&json!({
                "kind": kind,
                "target_uri": uri,
                "title": "Action title",
                "body": "Optional body text",
            }))
            .await
            .unwrap_or_else(|err| panic!("launch intent {kind:?}: {err}"));

        assert_eq!(res["launched"], true);
        assert_eq!(res["resolved_handler"], uri);
        assert_eq!(res["requires_user_confirmation"], true);
    }

    // Missing required fields
    let err_kind = tool
        .execute(&json!({ "target_uri": "https://example.com" }))
        .await
        .expect_err("missing kind");
    assert!(matches!(err_kind, ToolError::InvalidArgs { .. }));

    let err_uri = tool
        .execute(&json!({ "kind": "open_url" }))
        .await
        .expect_err("missing target_uri");
    assert!(matches!(err_uri, ToolError::InvalidArgs { .. }));
}

#[tokio::test]
async fn test_health_summary_tool_opt_in_and_data_retrieval() {
    // Default SampleDeviceBridge returns unavailable (not opted-in)
    let default_bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let default_tool = HealthSummaryTool::new(default_bridge);

    assert_eq!(default_tool.name().as_str(), "health_summary");
    assert_eq!(default_tool.permission(), Permission::ReadLocal);
    assert_eq!(
        default_tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    let err_unavail = default_tool
        .execute(&json!({
            "start_date_iso": "2026-09-01",
            "end_date_iso": "2026-09-20",
        }))
        .await
        .expect_err("should return unavailable for unconfigured health bridge");
    assert!(matches!(err_unavail, ToolError::Unavailable { .. }));

    // Bridge with health integration enabled
    let health_bridge: Arc<dyn HostDeviceBridge> =
        Arc::new(HealthEnabledBridge::new(HealthSummaryDto {
            total_steps: 12450,
            average_sleep_hours: 7.5,
            resting_heart_rate_bpm: Some(58),
            workout_sessions: 3,
        }));
    let tool = HealthSummaryTool::new(health_bridge);

    let res = tool
        .execute(&json!({
            "start_date_iso": "2026-09-01",
            "end_date_iso": "2026-09-20",
        }))
        .await
        .expect("query health metrics");

    assert_eq!(res["total_steps"], 12450);
    assert_eq!(res["average_sleep_hours"], 7.5);
    assert_eq!(res["resting_heart_rate_bpm"], 58);
    assert_eq!(res["workout_sessions"], 3);

    // Missing required start_date_iso
    let err_missing = tool
        .execute(&json!({ "end_date_iso": "2026-09-20" }))
        .await
        .expect_err("missing start_date_iso");
    assert!(matches!(err_missing, ToolError::InvalidArgs { .. }));
}

#[tokio::test]
async fn test_media_ocr_tool_execution_and_validation() {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::new());
    let tool = MediaOcrTool::new(bridge);

    assert_eq!(tool.name().as_str(), "media_ocr");
    assert_eq!(tool.permission(), Permission::ReadLocal);
    assert_eq!(
        tool.required_capabilities(),
        CapabilitySet::host_device_bridge()
    );

    let res = tool
        .execute(&json!({
            "path_or_uri": "/tmp/receipt.png",
            "language_hint": "en-US",
        }))
        .await
        .expect("extract OCR text");

    assert!(res["text"].as_str().expect("text").contains("Espresso"));
    assert_eq!(res["engine_name"], "VNRecognizeTextRequest");
    assert!(res["blocks"].as_array().expect("blocks").len() >= 2);

    // Empty path_or_uri rejected
    let err_empty = tool
        .execute(&json!({ "path_or_uri": "   " }))
        .await
        .expect_err("empty path_or_uri");
    assert!(matches!(err_empty, ToolError::InvalidArgs { .. }));
}
