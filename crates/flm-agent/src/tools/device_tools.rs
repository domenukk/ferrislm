#![forbid(unsafe_code)]
//! Executable `Tool` implementations for the 8 host device capabilities (`L65.1`, `L71.D.2`).
//!
//! Exposes calendar, contacts, location, status, OCR, external intents, and health metrics
//! to `flm-agent`'s `ToolRegistry` through the unified [`HostDeviceBridge`].

use std::{fmt, sync::Arc};

use serde::{Deserialize, Serialize};

use super::{
    device::{
        CalendarQueryRequest, ContactsSearchRequest, CreateCalendarEventRequest, DeviceBridgeError,
        DeviceInfoTool, ExternalIntentKind, ExternalIntentSpec, HealthQueryRequest,
        HostDeviceBridge, ImageSourceSpec, PendingContactCreate, TOOL_NAME_CALENDAR_CREATE,
        TOOL_NAME_CALENDAR_QUERY, TOOL_NAME_CONTACTS_CREATE, TOOL_NAME_CONTACTS_SEARCH,
        TOOL_NAME_DEVICE_LOCATION, TOOL_NAME_DEVICE_STATUS, TOOL_NAME_EXTERNAL_INTENT,
        TOOL_NAME_HEALTH_SUMMARY, TOOL_NAME_MEDIA_OCR,
    },
    device_intents::{DENIED_INTENT_URI_SCHEMES, SELF_ANDROID_PACKAGE_NAME},
};

const ALLOWED_SCHEMES_NAVIGATION_MAPS: &[&str] = &["maps", "geo", "https"];
const ALLOWED_SCHEMES_COMPOSE_EMAIL: &[&str] = &["mailto"];
const ALLOWED_SCHEMES_COMPOSE_SMS: &[&str] = &["sms", "smsto"];
const ALLOWED_SCHEMES_DIAL_PHONE: &[&str] = &["tel"];
const ALLOWED_SCHEMES_SHARE_FILE: &[&str] = &["content"];
const ALLOWED_SCHEMES_OPEN_URL: &[&str] = &["https", "http"];
const ALLOWED_OWN_FILEPROVIDER_SUBPATHS: &[&str] = &["shared_outbound/", "workspace/"];

fn is_allowed_own_fileprovider_uri(uri_lower: &str) -> bool {
    let authority_prefix = format!("content://{SELF_ANDROID_PACKAGE_NAME}.fileprovider/");
    let Some(rest) = uri_lower.strip_prefix(&authority_prefix) else {
        return false;
    };
    let Some(after_subpath) = ALLOWED_OWN_FILEPROVIDER_SUBPATHS
        .iter()
        .find_map(|sub| rest.strip_prefix(sub))
    else {
        return false;
    };
    !after_subpath.is_empty()
        && !after_subpath.contains("..")
        && !after_subpath.contains('\\')
        && !after_subpath.contains("%2e")
        && !after_subpath.contains("%2f")
        && !after_subpath.contains("%5c")
        && !after_subpath.contains("%00")
}

/// Validates an [`ExternalIntentSpec`] against the per-kind URI scheme allowlist and
/// `com.ferrislm.app` self-package denylist (`P0-5`).
///
/// # Errors
/// Returns [`DeviceBridgeError::InvalidInput`] when the URI is empty, malformed, targets
/// `com.ferrislm.app`, uses a blocked scheme (`file:`, `intent:`, `javascript:`, `data:`,
/// `android-app:`, `vbscript:`), or uses a scheme disallowed for `intent.kind`.
pub fn validate_external_intent(intent: &ExternalIntentSpec) -> Result<String, DeviceBridgeError> {
    let uri = intent.target_uri.trim();
    if uri.is_empty() || uri.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(DeviceBridgeError::InvalidInput {
            reason: "target_uri must be non-empty without control characters".to_owned(),
        });
    }
    let Some((scheme_raw, rest)) = uri.split_once(':') else {
        return Err(DeviceBridgeError::InvalidInput {
            reason: format!("invalid or missing URI scheme in target_uri '{uri}'"),
        });
    };
    let valid_scheme = !scheme_raw.is_empty()
        && scheme_raw
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic())
        && scheme_raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    if !valid_scheme || rest.trim().is_empty() {
        return Err(DeviceBridgeError::InvalidInput {
            reason: format!("invalid or missing URI scheme in target_uri '{uri}'"),
        });
    }
    let scheme = scheme_raw.to_ascii_lowercase();
    if DENIED_INTENT_URI_SCHEMES.contains(&scheme.as_str()) {
        return Err(DeviceBridgeError::InvalidInput {
            reason: format!("URI scheme '{scheme}:' is blocked by external_intent policy"),
        });
    }
    let uri_lower = uri.to_ascii_lowercase();
    let is_own_fileprovider =
        intent.kind == ExternalIntentKind::ShareFile && is_allowed_own_fileprovider_uri(&uri_lower);
    if !is_own_fileprovider
        && (uri_lower.contains(&format!("://{SELF_ANDROID_PACKAGE_NAME}"))
            || uri_lower.contains(&format!(":{SELF_ANDROID_PACKAGE_NAME}")))
    {
        return Err(DeviceBridgeError::InvalidInput {
            reason: format!("targeting self-package '{SELF_ANDROID_PACKAGE_NAME}' is forbidden"),
        });
    }
    let allowed = match intent.kind {
        ExternalIntentKind::NavigationMaps => ALLOWED_SCHEMES_NAVIGATION_MAPS,
        ExternalIntentKind::ComposeEmail => ALLOWED_SCHEMES_COMPOSE_EMAIL,
        ExternalIntentKind::ComposeSms => ALLOWED_SCHEMES_COMPOSE_SMS,
        ExternalIntentKind::DialPhone => ALLOWED_SCHEMES_DIAL_PHONE,
        ExternalIntentKind::ShareFile => ALLOWED_SCHEMES_SHARE_FILE,
        ExternalIntentKind::OpenUrl => ALLOWED_SCHEMES_OPEN_URL,
    };
    if !allowed.contains(&scheme.as_str()) {
        return Err(DeviceBridgeError::InvalidInput {
            reason: format!(
                "URI scheme '{scheme}:' is not allowed for {:?} (permitted: {})",
                intent.kind,
                allowed.join(", ")
            ),
        });
    }
    Ok(scheme)
}
use crate::{
    permission::Permission,
    registry::{RegistryError, ToolRegistry},
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
};

/// Canonical provenance URI for host device capabilities reading external untrusted input (`L83.C`).
pub const UNTRUSTED_EXTERNAL_DEVICE_URI: &str = "device://untrusted_external_input";

/// Hardware-accelerated on-device NPU/ANE OCR tool (`media_ocr`, `L65.3`).
pub struct MediaOcrTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for MediaOcrTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MediaOcrTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl MediaOcrTool {
    /// Creates a new [`MediaOcrTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_media_ocr_description());
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    MediaOcrTool,
    ImageSourceSpec,
    TOOL_NAME_MEDIA_OCR,
    "Extract text from images using hardware-accelerated NPU/ANE OCR.",
    crate::prompts::render_tool_media_ocr_description
);

impl Tool for MediaOcrTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::UntrustedNetwork
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn replayed_provenance(
        &self,
        _output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        Some(crate::provenance::Provenance::Network {
            url: UNTRUSTED_EXTERNAL_DEVICE_URI.to_owned(),
        })
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let image_spec =
            ImageSourceSpec::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid media_ocr arguments: {err}"),
            })?;
        if image_spec.path_or_uri.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "path_or_uri must not be empty".to_owned(),
            });
        }
        let ocr_result = self
            .bridge
            .extract_ocr_text(&image_spec)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(ocr_result).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing OcrExtractionResult: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Built-in `device_status` tool exposing [`HostDeviceBridge::probe_device_status`] to `flm-agent`.
pub struct DeviceStatusTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for DeviceStatusTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceStatusTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl DeviceStatusTool {
    /// Creates a new [`DeviceStatusTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_device_status_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    DeviceStatusTool,
    llm_tool::EmptyParams,
    TOOL_NAME_DEVICE_STATUS,
    "Probe battery, charging, thermal, and memory telemetry.",
    crate::prompts::render_tool_device_status_description
);

impl Tool for DeviceStatusTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let status = self
            .bridge
            .probe_device_status()
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(status).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing DeviceStatusDto: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Native calendar query tool (`calendar_query`, `L65.1`).
pub struct CalendarQueryTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for CalendarQueryTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CalendarQueryTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl CalendarQueryTool {
    /// Creates a new [`CalendarQueryTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_calendar_query_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    CalendarQueryTool,
    CalendarQueryRequest,
    TOOL_NAME_CALENDAR_QUERY,
    "Query native calendar events within a time window.",
    crate::prompts::render_tool_calendar_query_description
);

impl Tool for CalendarQueryTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::UntrustedNetwork
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn replayed_provenance(
        &self,
        _output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        Some(crate::provenance::Provenance::Network {
            url: UNTRUSTED_EXTERNAL_DEVICE_URI.to_owned(),
        })
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let req =
            CalendarQueryRequest::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid calendar_query arguments: {err}"),
            })?;
        let events = self
            .bridge
            .query_calendar(&req)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(events).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing calendar events: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Native calendar event creation tool (`calendar_create`, `L65.1`).
pub struct CalendarCreateTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for CalendarCreateTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CalendarCreateTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl CalendarCreateTool {
    /// Creates a new [`CalendarCreateTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_calendar_create_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    CalendarCreateTool,
    CreateCalendarEventRequest,
    TOOL_NAME_CALENDAR_CREATE,
    "Create a new native calendar event.",
    crate::prompts::render_tool_calendar_create_description
);

impl Tool for CalendarCreateTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let req = CreateCalendarEventRequest::deserialize(args).map_err(|err| {
            ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid calendar_create arguments: {err}"),
            }
        })?;
        let event = self
            .bridge
            .create_calendar_event(&req)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(event).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing created calendar event: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Native address book contact search tool (`contacts_search`, `L65.1`).
pub struct ContactsSearchTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for ContactsSearchTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContactsSearchTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl ContactsSearchTool {
    /// Creates a new [`ContactsSearchTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_contacts_search_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    ContactsSearchTool,
    ContactsSearchRequest,
    TOOL_NAME_CONTACTS_SEARCH,
    "Search native address book contacts.",
    crate::prompts::render_tool_contacts_search_description
);

impl Tool for ContactsSearchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::UntrustedNetwork
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn replayed_provenance(
        &self,
        _output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        Some(crate::provenance::Provenance::Network {
            url: UNTRUSTED_EXTERNAL_DEVICE_URI.to_owned(),
        })
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let req =
            ContactsSearchRequest::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid contacts_search arguments: {err}"),
            })?;
        let contacts = self
            .bridge
            .search_contacts(&req)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(contacts).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing contacts: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Native address book contact creation tool (`contacts_create`, `P1-1`).
pub struct ContactsCreateTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for ContactsCreateTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContactsCreateTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl ContactsCreateTool {
    /// Creates a new [`ContactsCreateTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_contacts_create_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    ContactsCreateTool,
    PendingContactCreate,
    TOOL_NAME_CONTACTS_CREATE,
    "Create a native address book contact.",
    crate::prompts::render_tool_contacts_create_description
);

impl Tool for ContactsCreateTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let req =
            PendingContactCreate::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid contacts_create arguments: {err}"),
            })?;
        if req.display_name.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "display_name must not be empty".to_owned(),
            });
        }
        let created = self
            .bridge
            .create_contact(&req)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(created).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing created contact: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Request parameters for querying device location (`device_location`, `L65.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeviceLocationRequest {
    /// Whether to reverse-geocode coordinates into street address, city, and country.
    #[serde(default)]
    pub include_reverse_geocode: Option<bool>,
}

/// Native geolocation and motion state tool (`device_location`, `L65.1`).
pub struct DeviceLocationTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for DeviceLocationTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceLocationTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl DeviceLocationTool {
    /// Creates a new [`DeviceLocationTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_device_location_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    DeviceLocationTool,
    DeviceLocationRequest,
    TOOL_NAME_DEVICE_LOCATION,
    "Query GPS location and physical motion state.",
    crate::prompts::render_tool_device_location_description
);

impl Tool for DeviceLocationTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::PrivateData
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let req =
            DeviceLocationRequest::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid device_location arguments: {err}"),
            })?;
        let loc = self
            .bridge
            .query_location_and_motion(req.include_reverse_geocode.is_none_or(|v| v))
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(loc).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing location: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Native external OS intent launching tool (`external_intent`, `L65.1`).
pub struct ExternalIntentTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for ExternalIntentTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalIntentTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl ExternalIntentTool {
    /// Creates a new [`ExternalIntentTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_external_intent_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    ExternalIntentTool,
    ExternalIntentSpec,
    TOOL_NAME_EXTERNAL_INTENT,
    "Launch native OS external intents.",
    crate::prompts::render_tool_external_intent_description
);

impl Tool for ExternalIntentTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let intent =
            ExternalIntentSpec::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid external_intent arguments: {err}"),
            })?;
        let validated_scheme = validate_external_intent(&intent)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        tracing::trace!(scheme = %validated_scheme, "validated external_intent tool invocation");
        let res = self
            .bridge
            .launch_external_intent(&intent)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing intent result: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Opt-in health summary metrics tool (`health_summary`, `L65.1`).
pub struct HealthSummaryTool {
    spec: ToolSpec,
    bridge: Arc<dyn HostDeviceBridge>,
}

impl fmt::Debug for HealthSummaryTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HealthSummaryTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl HealthSummaryTool {
    /// Creates a new [`HealthSummaryTool`] backed by `bridge`.
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_health_summary_description(),
        );
        Self { spec, bridge }
    }
}

crate::impl_rust_tool_for!(
    HealthSummaryTool,
    HealthQueryRequest,
    TOOL_NAME_HEALTH_SUMMARY,
    "Query opt-in health summary metrics.",
    crate::prompts::render_tool_health_summary_description
);

impl Tool for HealthSummaryTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::PrivateData
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::host_device_bridge()
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let req = HealthQueryRequest::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid health_summary arguments: {err}"),
        })?;
        let summary = self
            .bridge
            .query_health_summary(&req)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(summary).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing health summary: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Registers all 8 host device tools without running a catalog/Python sync pass.
///
/// # Errors
/// Returns [`RegistryError`] if tool registration fails.
pub(crate) fn register_all_device_tools_nosync(
    registry: &mut ToolRegistry,
    bridge: Arc<dyn HostDeviceBridge>,
) -> Result<(), RegistryError> {
    registry.register_or_replace_llm_tool_nosync(DeviceInfoTool::with_bridge(Some(Arc::clone(
        &bridge,
    ))))?;
    registry.register_or_replace_llm_tool_nosync(MediaOcrTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(DeviceStatusTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(CalendarQueryTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(CalendarCreateTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(ContactsCreateTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(ContactsSearchTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(DeviceLocationTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(ExternalIntentTool::new(Arc::clone(&bridge)))?;
    registry.register_or_replace_llm_tool_nosync(HealthSummaryTool::new(bridge))?;
    Ok(())
}

/// Registers all 8 host device tools into a [`ToolRegistry`].
///
/// Registers `media_ocr`, `device_status`, `calendar_query`, `calendar_create`,
/// `contacts_search`, `device_location`, `external_intent`, and `health_summary`.
///
/// # Errors
/// Returns [`RegistryError`] if tool registration fails.
pub fn register_all_device_tools(
    registry: &mut ToolRegistry,
    bridge: Arc<dyn HostDeviceBridge>,
) -> Result<(), RegistryError> {
    register_all_device_tools_nosync(registry, bridge)?;
    if registry.has_python_tool() {
        registry.sync_python_tool();
    }
    Ok(())
}

/// Alias for [`register_all_device_tools`] matching `register_device_tools` convention.
///
/// # Errors
/// Returns [`RegistryError`] if tool registration fails.
pub fn register_device_tools(
    registry: &mut ToolRegistry,
    bridge: Arc<dyn HostDeviceBridge>,
) -> Result<(), RegistryError> {
    register_all_device_tools(registry, bridge)
}

/// Registers the host device tools into a [`ToolRegistry`].
///
/// # Errors
/// Returns [`RegistryError`] if tool registration fails.
pub fn register_host_device_tools(
    registry: &mut ToolRegistry,
    bridge: Arc<dyn HostDeviceBridge>,
) -> Result<(), RegistryError> {
    register_all_device_tools(registry, bridge)
}
