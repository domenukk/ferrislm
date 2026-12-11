#![forbid(unsafe_code)]
//! Unified host and mobile system device bridge (`HostDeviceBridge`) (`L65.1`, `L65.3`, `L65.4`, `L65.5`).
//!
//! Provides schema DTOs, the hardware NPU/ANE OCR tool (`MediaOcrTool`), thermal/battery
//! autonomous model routing (`DeviceStatusPolicy`), and motion-aware hands-free auto-TTS.
use std::{fmt, sync::Arc};

use flm_config::TtsResponseMode;
use serde::{Deserialize, Serialize};

pub use crate::tools::device_telemetry::*;
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    types::ToolName,
};

/// Canonical tool name for basic runtime platform info (`device_info`).
pub const TOOL_NAME_DEVICE_INFO: &str = "device_info";
/// Canonical tool name for querying native calendar events (`calendar_query`).
pub const TOOL_NAME_CALENDAR_QUERY: &str = "calendar_query";
/// Canonical tool name for creating a native calendar event (`calendar_create`).
pub const TOOL_NAME_CALENDAR_CREATE: &str = "calendar_create";
/// Canonical tool name for searching native address book contacts (`contacts_search`).
pub const TOOL_NAME_CONTACTS_SEARCH: &str = "contacts_search";
/// Canonical tool name for querying GPS location and physical motion state (`device_location`).
pub const TOOL_NAME_DEVICE_LOCATION: &str = "device_location";
/// Canonical tool name for probing battery, charging, thermal, and memory telemetry (`device_status`).
pub const TOOL_NAME_DEVICE_STATUS: &str = "device_status";
/// Canonical tool name for hardware-accelerated NPU/ANE OCR text extraction (`media_ocr`).
pub const TOOL_NAME_MEDIA_OCR: &str = "media_ocr";
/// Canonical tool name for launching native OS external intents (`external_intent`).
pub const TOOL_NAME_EXTERNAL_INTENT: &str = "external_intent";
/// Canonical tool name for opt-in health summary metrics (`health_summary`).
pub const TOOL_NAME_HEALTH_SUMMARY: &str = "health_summary";

/// Default engine identifier reported by [`DeviceInfoTool`].
pub const ENGINE_IDENTIFIER_FLM: &str = "flm";
/// Fallback CPU core count when OS parallelism query is unavailable.
pub const FALLBACK_CPU_CORE_COUNT: usize = 1;
/// Battery percentage threshold (`<= 20%`) below which unplugged devices downgrade to `edge0-8b`.
pub const BATTERY_SAVER_THRESHOLD_PERCENT: u8 = 20;
/// Canonical model identifier for the fast 8B tier (`edge0-8b`).
pub const MODEL_ID_EDGE0_8B: &str = "edge0-8b";
/// Canonical model identifier for the heavy 35B MoE tier (`edge0-35b`).
pub const MODEL_ID_EDGE0_35B: &str = "edge0-35b";
/// Substring marker identifying 35B-class heavy checkpoints.
pub const HEAVY_MODEL_35B_MARKER: &str = "35b";
/// UI status badge emitted when thermal or battery saver routing is active (`L65.4`).
pub const BATTERY_SAVER_STATUS_BADGE: &str = "⚡ Battery Saver · 8B";
/// Apple Vision Neural Engine OCR backend identifier (`VNRecognizeTextRequest`).
pub const OCR_ENGINE_APPLE_VISION_ANE: &str = "VNRecognizeTextRequest";
/// Google ML Kit Text Recognition v2 NPU backend identifier (`google_mlkit_text_recognition`).
pub const OCR_ENGINE_GOOGLE_MLKIT_NPU: &str = "google_mlkit_text_recognition";

/// Backwards-compatible alias for [`DeviceInfoDto`].
pub type DeviceInfoResult = DeviceInfoDto;

/// Built-in tool for querying hardware and platform environment details (`device_info`, `L73.B.1`).
#[derive(Clone)]
pub struct DeviceInfoTool {
    spec: ToolSpec,
    bridge: Option<Arc<dyn HostDeviceBridge>>,
}

impl fmt::Debug for DeviceInfoTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceInfoTool")
            .field("spec", &self.spec)
            .field("has_bridge", &self.bridge.is_some())
            .finish_non_exhaustive()
    }
}

impl DeviceInfoTool {
    /// Creates a new [`DeviceInfoTool`] instance with desktop fallback.
    #[must_use]
    pub fn new() -> Self {
        Self::with_bridge(None)
    }

    /// Creates a new [`DeviceInfoTool`] backed by an optional [`HostDeviceBridge`].
    #[must_use]
    pub fn with_bridge(bridge: Option<Arc<dyn HostDeviceBridge>>) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_device_info_description());

        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    DeviceInfoTool,
    llm_tool::EmptyParams,
    TOOL_NAME_DEVICE_INFO,
    "Query hardware and platform environment details.",
    crate::prompts::render_tool_device_info_description
);

impl Default for DeviceInfoTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for DeviceInfoTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let res = match &self.bridge {
            Some(bridge) => bridge
                .probe_device_info()
                .map_err(|err| err.into_tool_error(self.name().clone()))?,
            None => DeviceInfoDto::default_desktop(),
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing device info: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }
}

// ============================================================================
// Track L65.1: HostDeviceBridge Trait Seam & Schema DTOs
// ============================================================================

/// Strongly-typed error returned by [`HostDeviceBridge`] implementations (`L65.1`).
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceBridgeError {
    /// The requested hardware sensor or OS integration is unavailable on this host.
    #[error("device capability '{capability}' is unavailable: {reason}")]
    Unavailable {
        /// Name of the capability or sensor (`battery`, `thermal`, `calendar`, etc.).
        capability: String,
        /// Explanation of why the capability is absent or unsupported.
        reason: String,
    },
    /// OS runtime permission was denied by the user or system policy.
    #[error("OS permission denied for '{capability}': {reason}")]
    PermissionDenied {
        /// Name of the capability requiring permission.
        capability: String,
        /// Reason for permission denial.
        reason: String,
    },
    /// Input request parameters failed validation.
    #[error("invalid device bridge request: {reason}")]
    InvalidInput {
        /// Validation failure description.
        reason: String,
    },
    /// Native plugin or OS command execution failed.
    #[error("device bridge execution failed in '{capability}': {reason}")]
    ExecutionFailed {
        /// Name of the capability that failed.
        capability: String,
        /// Detailed failure message.
        reason: String,
    },
}

impl DeviceBridgeError {
    /// Converts a [`DeviceBridgeError`] into a [`ToolError`] for the given tool name.
    #[must_use]
    pub fn into_tool_error(self, tool_name: ToolName) -> ToolError {
        match self {
            Self::Unavailable { capability, reason } => ToolError::Unavailable {
                name: tool_name,
                detail: format!("{capability}: {reason}"),
            },
            Self::PermissionDenied { capability, reason } => ToolError::PermissionDenied {
                name: tool_name,
                permission: Permission::ReadLocal,
                reason: format!("{capability}: {reason}"),
            },
            Self::InvalidInput { reason } => ToolError::InvalidArgs {
                name: tool_name,
                reason,
            },
            Self::ExecutionFailed { capability, reason } => ToolError::ExecutionFailed {
                name: tool_name,
                message: format!("{capability}: {reason}"),
            },
        }
    }
}

/// Request parameters for querying native calendar events (`calendar_query`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CalendarQueryRequest {
    /// Start of the query window in ISO-8601 UTC format (`YYYY-MM-DDTHH:MM:SSZ`).
    pub start_time_iso: String,
    /// End of the query window in ISO-8601 UTC format (`YYYY-MM-DDTHH:MM:SSZ`).
    pub end_time_iso: String,
    /// Optional filter by calendar name (e.g., `"Work"`, `"Personal"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calendar_name: Option<String>,
    /// Optional text search query matching event titles or locations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_query: Option<String>,
    /// Maximum number of events to return.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

/// Request parameters for creating a native calendar event (`calendar_create`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CreateCalendarEventRequest {
    /// Title of the calendar appointment.
    pub title: String,
    /// Event start timestamp in ISO-8601 format.
    pub start_time_iso: String,
    /// Event end timestamp in ISO-8601 format.
    pub end_time_iso: String,
    /// Optional physical location or meeting link.
    #[serde(default)]
    pub location: Option<String>,
    /// Optional attendee email addresses.
    #[serde(default)]
    pub attendees: Vec<String>,
    /// Optional event description or agenda notes.
    #[serde(default)]
    pub notes: Option<String>,
    /// Optional reminder lead time in minutes prior to start.
    #[serde(default)]
    pub reminder_minutes: Option<u32>,
}

/// Structured representation of a native calendar appointment (`L65.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CalendarEventDto {
    /// Unique native calendar event identifier.
    pub event_id: String,
    /// Event title.
    pub title: String,
    /// Event start timestamp in ISO-8601 format.
    pub start_time_iso: String,
    /// Event end timestamp in ISO-8601 format.
    pub end_time_iso: String,
    /// Optional physical location or virtual room URL.
    #[serde(default)]
    pub location: Option<String>,
    /// Attendee email addresses or display names.
    #[serde(default)]
    pub attendees: Vec<String>,
    /// Optional notes or description.
    #[serde(default)]
    pub notes: Option<String>,
}

/// Request parameters for searching the device's address book (`contacts_search`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContactsSearchRequest {
    /// Name, phone prefix, or email substring to search for.
    pub query: String,
    /// Optional company or organization filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organization: Option<String>,
    /// Maximum number of matching contacts to return.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

/// Structured contact card returned from the host address book (`L65.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContactEntryDto {
    /// Unique contact identifier.
    pub contact_id: String,
    /// Full formatted display name.
    pub display_name: String,
    /// Associated email addresses.
    #[serde(default)]
    pub emails: Vec<String>,
    /// Associated phone numbers.
    #[serde(default)]
    pub phones: Vec<String>,
    /// Optional company or organization name.
    #[serde(default)]
    pub organization: Option<String>,
    /// Optional ISO-8601 birthday (`YYYY-MM-DD`).
    #[serde(default)]
    pub birthday: Option<String>,
}

/// Type alias matching the `ContactDto` naming in `docs/agent/mobile_and_system_tools.md`.
pub type ContactDto = ContactEntryDto;

/// Physical activity and motion classification reported by `CoreMotion` / Android Activity Recognition (`L65.1`, `L65.5`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum MotionActivityState {
    /// Device is stationary on a desk or held still.
    Stationary,
    /// User is walking at pedestrian pace.
    Walking,
    /// User is running or jogging.
    Running,
    /// User is operating or riding in a motor vehicle.
    Driving,
    /// User is riding a bicycle.
    Cycling,
    /// Motion sensor state is unknown or uncalibrated.
    #[default]
    Unknown,
}

impl MotionActivityState {
    /// Returns the canonical `snake_case` string representation of this motion state.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stationary => "stationary",
            Self::Walking => "walking",
            Self::Running => "running",
            Self::Driving => "driving",
            Self::Cycling => "cycling",
            Self::Unknown => "unknown",
        }
    }

    /// Returns `true` when the user is actively in motion where hands-free voice output is preferred (`Driving` or `Walking`).
    #[must_use]
    pub const fn is_hands_free_motion(self) -> bool {
        matches!(self, Self::Driving | Self::Walking)
    }
}

impl fmt::Display for MotionActivityState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// GPS coordinates, reverse-geocoded place metadata, and motion activity (`device_location`, `L65.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeviceLocationDto {
    /// WGS84 latitude in decimal degrees.
    pub latitude_deg: f64,
    /// WGS84 longitude in decimal degrees.
    pub longitude_deg: f64,
    /// Optional altitude in meters above sea level.
    #[serde(default)]
    pub altitude_m: Option<f64>,
    /// Horizontal accuracy radius in meters.
    #[serde(default)]
    pub accuracy_m: Option<f64>,
    /// Optional reverse-geocoded street address.
    #[serde(default)]
    pub street_address: Option<String>,
    /// Optional reverse-geocoded city or locality name.
    #[serde(default)]
    pub city: Option<String>,
    /// Optional postal or ZIP code.
    #[serde(default)]
    pub postal_code: Option<String>,
    /// Optional country name or ISO country code.
    #[serde(default)]
    pub country: Option<String>,
    /// Optional IANA timezone identifier (e.g., `"Europe/Zurich"`).
    #[serde(default)]
    pub timezone: Option<String>,
    /// Current physical motion state (`Stationary`, `Walking`, `Running`, `Driving`, `Cycling`, `Unknown`).
    pub motion_state: MotionActivityState,
    /// Whether wired or Bluetooth headphones/car audio are currently routed.
    #[serde(default)]
    pub headphones_connected: bool,
}

/// Host operating system thermal pressure tier (`L65.1`, `L65.4`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    /// Normal operating temperature.
    #[default]
    Nominal,
    /// Slightly elevated temperature; fans may spin up on active-cooled hosts.
    Fair,
    /// Serious thermal pressure; triggers automatic downgrade from `edge0-35b` to `edge0-8b`.
    Serious,
    /// Critical thermal throttling; background tasks and heavy MoE prefetching must pause.
    Critical,
}

impl ThermalState {
    /// Returns the canonical `snake_case` wire label for this thermal state.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }
}

impl fmt::Display for ThermalState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Normalized bounding box (`0.0..=1.0` or pixel coordinates) for an OCR text block (`L65.3`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OcrBoundingBox {
    /// Left X coordinate.
    pub x: f32,
    /// Top Y coordinate.
    pub y: f32,
    /// Box width.
    pub width: f32,
    /// Box height.
    pub height: f32,
}

/// Individual text region extracted by hardware NPU/ANE OCR (`L65.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OcrTextBlock {
    /// Recognized text string within this block.
    pub text: String,
    /// Recognition confidence score (`0.0..=1.0`).
    pub confidence: f32,
    /// Spatial bounding box of the recognized block.
    pub bounding_box: OcrBoundingBox,
}

/// Input specification for hardware-accelerated OCR (`media_ocr`, `L65.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImageSourceSpec {
    /// Local file path, photo library asset URI, or camera capture identifier.
    pub path_or_uri: String,
    /// Optional BCP-47 language hint (e.g., `"en-US"`, `"de-CH"`).
    #[serde(default)]
    pub language_hint: Option<String>,
}

/// Structured output from hardware NPU/ANE OCR (`VNRecognizeTextRequest` / `google_mlkit_text_recognition`, `L65.1`, `L65.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OcrExtractionResult {
    /// Full concatenated text recognized across all blocks in reading order.
    pub text: String,
    /// Structured text blocks with confidence scores and bounding boxes.
    pub blocks: Vec<OcrTextBlock>,
    /// Identifier of the hardware OCR engine (`VNRecognizeTextRequest`, `google_mlkit_text_recognition`, etc.).
    pub engine_name: String,
    /// Measured hardware OCR execution latency in milliseconds.
    pub latency_ms: u64,
}

/// Category of native OS intent to launch via `external_intent` (`L65.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExternalIntentKind {
    /// Turn-by-turn navigation (`maps://` or `geo:`).
    NavigationMaps,
    /// Pre-filled email draft (`mailto:`).
    ComposeEmail,
    /// Pre-filled SMS/iMessage compose (`sms:`).
    ComposeSms,
    /// Native phone dialer (`tel:`).
    DialPhone,
    /// Native OS Share Sheet (`UIActivityViewController` / Android `ACTION_SEND`).
    ShareFile,
    /// Open external HTTP/HTTPS or custom scheme URL.
    OpenUrl,
}

/// Specification of a native OS intent to launch (`external_intent`, `L65.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExternalIntentSpec {
    /// Category of external intent.
    pub kind: ExternalIntentKind,
    /// Target URI (`mailto:alex@example.com`, `maps://?q=Zurich`, file path, etc.).
    pub target_uri: String,
    /// Optional subject line or share sheet title.
    #[serde(default)]
    pub title: Option<String>,
    /// Optional message body for email/SMS pre-fill.
    #[serde(default)]
    pub body: Option<String>,
}

/// Result of launching or staging a native OS intent (`L65.1`, `L72.B.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IntentExecutionResult {
    /// Assigned intent handle (`int_0001`) when registered in `AgentInbox` (`L72.B.7`).
    #[serde(default)]
    pub intent_id: Option<crate::durable::IntentId>,
    /// True if the intent was handed off to the host OS handler.
    pub launched: bool,
    /// Name or URI scheme of the resolved handler application.
    pub resolved_handler: String,
    /// True if user confirmation via `NativeActionPreviewCard` was required.
    pub requires_user_confirmation: bool,
}

/// Request parameters for querying aggregated health metrics (`health_summary`, `L65.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HealthQueryRequest {
    /// Start date in ISO-8601 format (`YYYY-MM-DD`).
    pub start_date_iso: String,
    /// End date in ISO-8601 format (`YYYY-MM-DD`).
    pub end_date_iso: String,
}

/// Aggregated daily health summary from `HealthKit` / Health Connect (`L65.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HealthSummaryDto {
    /// Total step count across the requested window.
    pub total_steps: u64,
    /// Mean nightly sleep duration in hours.
    pub average_sleep_hours: f32,
    /// Optional resting heart rate in beats per minute.
    #[serde(default)]
    pub resting_heart_rate_bpm: Option<u16>,
    /// Count of recorded workout sessions in the window.
    pub workout_sessions: usize,
}

/// Unified platform abstraction seam connecting `flm-agent` tools and policies to iOS, Android,
/// macOS, Linux, and Windows native device capabilities (`L65.1`).
pub trait HostDeviceBridge: Send + Sync {
    /// Queries native calendar appointments within `[start_time_iso, end_time_iso]`.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if calendar access is unavailable or denied.
    fn query_calendar(
        &self,
        req: &CalendarQueryRequest,
    ) -> Result<Vec<CalendarEventDto>, DeviceBridgeError>;

    /// Creates a new appointment in the user's native calendar.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if calendar creation fails or is denied.
    fn create_calendar_event(
        &self,
        req: &CreateCalendarEventRequest,
    ) -> Result<CalendarEventDto, DeviceBridgeError>;

    /// Searches the native address book for contacts matching `req`.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if contacts access is unavailable or denied.
    fn search_contacts(
        &self,
        req: &ContactsSearchRequest,
    ) -> Result<Vec<ContactEntryDto>, DeviceBridgeError>;

    /// Creates a new contact in the user's native address book (`contacts_create`, `P1-1`).
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if contact creation is unsupported, invalid, or denied.
    fn create_contact(
        &self,
        req: &PendingContactCreate,
    ) -> Result<ContactEntryDto, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_CONTACTS_CREATE.to_owned(),
            reason: format!(
                "contacts_create is not supported by this host bridge for '{}'",
                req.display_name
            ),
        })
    }

    /// Queries the current GPS coordinates, optional reverse-geocoded address, and motion state.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if location/motion services are disabled or unavailable.
    fn query_location_and_motion(
        &self,
        include_reverse_geocode: bool,
    ) -> Result<DeviceLocationDto, DeviceBridgeError>;

    /// Extracts structured text blocks from an image using on-device NPU/ANE OCR
    /// (`VNRecognizeTextRequest` on iOS/macOS or `google_mlkit_text_recognition` on Android).
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if the image is unreadable or no OCR engine is available.
    fn extract_ocr_text(
        &self,
        image_source: &ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError>;

    /// Probes comprehensive hardware and platform environment details (`device_info`, `L73.B.1`).
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if device information cannot be queried.
    fn probe_device_info(&self) -> Result<DeviceInfoDto, DeviceBridgeError> {
        Ok(DeviceInfoDto::default_desktop())
    }

    /// Probes real-time battery percentage, charging status, thermal state, and available RAM.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if host hardware telemetry cannot be read.
    fn probe_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError>;

    /// Launches a native OS external intent (`maps://`, `mailto:`, `sms:`, `tel:`, or Share Sheet).
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if no handler is available or execution fails.
    fn launch_external_intent(
        &self,
        intent: &ExternalIntentSpec,
    ) -> Result<IntentExecutionResult, DeviceBridgeError>;

    /// Queries opt-in aggregated health statistics over a date range.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if health integration is disabled or unavailable.
    fn query_health_summary(
        &self,
        req: &HealthQueryRequest,
    ) -> Result<HealthSummaryDto, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_HEALTH_SUMMARY.to_owned(),
            reason: format!(
                "health summary integration is opt-in and not enabled for window {}..{}",
                req.start_date_iso, req.end_date_iso
            ),
        })
    }
}

// ============================================================================
// Track L65.3: Hardware-Accelerated On-Device NPU/ANE OCR Tool (`media_ocr`)
// ============================================================================

pub use super::device_tools::{
    CalendarCreateTool, CalendarQueryTool, ContactsCreateTool, ContactsSearchTool,
    DeviceLocationRequest, DeviceLocationTool, DeviceStatusTool, ExternalIntentTool,
    HealthSummaryTool, MediaOcrTool, register_all_device_tools, register_device_tools,
    register_host_device_tools,
};

// ============================================================================
// Track L65.4: Thermal & Battery-Aware Autonomous Model Routing (`DeviceStatusPolicy`)
// ============================================================================

/// Routing outcome computed by [`DeviceStatusPolicy::select_autonomous_model`] (`L65.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRoutingDecision {
    /// Model identifier selected for the turn (`edge0-8b` when throttled, otherwise `requested_model`).
    pub selected_model: String,
    /// True if the requested heavy model was downgraded due to thermal or battery constraints.
    pub downgraded: bool,
    /// True if background speculative MoE expert prefetching must be paused to conserve power/thermals.
    pub pause_speculative_prefetch: bool,
    /// Optional status badge (`⚡ Battery Saver · 8B`) to display in the UI header.
    pub status_badge: Option<&'static str>,
}

/// Policy engine evaluating [`DeviceStatusDto`] telemetry for autonomous model routing (`L65.4`).
///
/// Autonomously downgrades heavy models (`edge0-35b` -> `edge0-8b`) when unplugged with low
/// battery (`<= 20%`) or when thermal state reaches [`ThermalState::Serious`] or [`ThermalState::Critical`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceStatusPolicy;

impl DeviceStatusPolicy {
    /// Selects the autonomous execution model given current [`DeviceStatusDto`] telemetry and
    /// `requested_model`.
    ///
    /// Automatically downgrades heavy models (`edge0-35b` -> `edge0-8b`) when unplugged with
    /// low battery (`!status.is_charging && status.battery_percent <= 20`) or when
    /// `status.thermal_state >= ThermalState::Serious`.
    #[must_use]
    pub fn select_autonomous_model(
        status: &DeviceStatusDto,
        requested_model: &str,
    ) -> ModelRoutingDecision {
        let low_unplugged_battery = !status.is_charging
            && status
                .battery_percent
                .is_some_and(|pct| pct <= BATTERY_SAVER_THRESHOLD_PERCENT);
        let serious_or_critical_thermal = status.thermal_state >= ThermalState::Serious;

        if low_unplugged_battery || serious_or_critical_thermal {
            let is_heavy_model = requested_model.eq_ignore_ascii_case(MODEL_ID_EDGE0_35B)
                || requested_model
                    .to_ascii_lowercase()
                    .contains(HEAVY_MODEL_35B_MARKER);
            let selected_model = if is_heavy_model {
                MODEL_ID_EDGE0_8B.to_owned()
            } else {
                requested_model.to_owned()
            };
            ModelRoutingDecision {
                selected_model,
                downgraded: is_heavy_model,
                pause_speculative_prefetch: true,
                status_badge: Some(BATTERY_SAVER_STATUS_BADGE),
            }
        } else {
            ModelRoutingDecision {
                selected_model: requested_model.to_owned(),
                downgraded: false,
                pause_speculative_prefetch: false,
                status_badge: None,
            }
        }
    }
}

// ============================================================================
// Track L65.5: Hands-Free Motion-Aware Auto-TTS
// ============================================================================

/// Evaluates whether Text-to-Speech (`flutter_tts`) should automatically activate based on the
/// user's physical [`MotionActivityState`] and configured [`TtsResponseMode`] (`L65.5`).
///
/// Returns `true` when `motion` is [`MotionActivityState::Driving`] or
/// [`MotionActivityState::Walking`] (unless `tts_mode` is explicitly [`TtsResponseMode::AlwaysDisabled`]),
/// or when `tts_mode` is [`TtsResponseMode::AlwaysEnabled`].
#[must_use]
pub const fn should_auto_enable_tts(
    motion: MotionActivityState,
    tts_mode: TtsResponseMode,
) -> bool {
    match tts_mode {
        TtsResponseMode::AlwaysDisabled => false,
        TtsResponseMode::AlwaysEnabled => true,
        TtsResponseMode::WhenInputWasStt => motion.is_hands_free_motion(),
    }
}

// ============================================================================
// UnconfiguredDeviceBridge (`L80.B.6`)
// ============================================================================

/// Default unconfigured [`HostDeviceBridge`] that returns [`DeviceBridgeError::Unavailable`]
/// when no platform host device bridge has been provided (`L80.B.6`).
#[derive(Debug, Default, Clone, Copy)]
pub struct UnconfiguredDeviceBridge;

impl UnconfiguredDeviceBridge {
    /// Creates an [`UnconfiguredDeviceBridge`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl HostDeviceBridge for UnconfiguredDeviceBridge {
    fn query_calendar(
        &self,
        _req: &CalendarQueryRequest,
    ) -> Result<Vec<CalendarEventDto>, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_CALENDAR_QUERY.to_owned(),
            reason: "host device bridge is not configured".to_owned(),
        })
    }

    fn create_calendar_event(
        &self,
        _req: &CreateCalendarEventRequest,
    ) -> Result<CalendarEventDto, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_CALENDAR_CREATE.to_owned(),
            reason: "host device bridge is not configured".to_owned(),
        })
    }

    fn search_contacts(
        &self,
        _req: &ContactsSearchRequest,
    ) -> Result<Vec<ContactEntryDto>, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_CONTACTS_SEARCH.to_owned(),
            reason: "host device bridge is not configured".to_owned(),
        })
    }

    fn query_location_and_motion(
        &self,
        _include_reverse_geocode: bool,
    ) -> Result<DeviceLocationDto, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_DEVICE_LOCATION.to_owned(),
            reason: "host device bridge is not configured".to_owned(),
        })
    }

    fn extract_ocr_text(
        &self,
        _image_source: &ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: "host device bridge is not configured".to_owned(),
        })
    }

    fn probe_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_DEVICE_STATUS.to_owned(),
            reason: "host device bridge is not configured".to_owned(),
        })
    }

    fn launch_external_intent(
        &self,
        _intent: &ExternalIntentSpec,
    ) -> Result<IntentExecutionResult, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_EXTERNAL_INTENT.to_owned(),
            reason: "host device bridge is not configured".to_owned(),
        })
    }
}

pub use super::device_host_bridge::{
    PendingContactCreate, SyncedHostDeviceState, SystemHostDeviceBridge, TOOL_NAME_CONTACTS_CREATE,
};

#[cfg(test)]
mod tests;

#[cfg(test)]
pub use tests::SampleDeviceBridge;
