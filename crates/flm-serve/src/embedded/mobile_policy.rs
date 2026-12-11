#![forbid(unsafe_code)]
//! Mobile thermal and battery serving admission policy and middleware (`L106.I.2`, `L181.A`).

use std::sync::{Mutex, OnceLock};

use axum::{
    Json,
    extract::Request,
    http::{HeaderValue, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};

/// Default minimum unplugged battery percentage (`15%`) before speculative depth clamping and admission rejection (`L106.I.2`).
pub const DEFAULT_MIN_BATTERY_PERCENT: u8 = 15;
/// Android `PowerManager.THERMAL_STATUS_MODERATE` (`2`) ceiling above which opt-in GPU pre-wake is suppressed.
pub const THERMAL_STATUS_MODERATE: u8 = 2;
/// Android `PowerManager.THERMAL_STATUS_SEVERE` (`4`) threshold (`L106.I.2`).
pub const THERMAL_STATUS_SEVERE: u8 = 4;
/// Android `PowerManager.THERMAL_STATUS_CRITICAL` (`5`) threshold (`L106.I.2`).
pub const THERMAL_STATUS_CRITICAL: u8 = 5;
/// Default `Retry-After` header value (`30` seconds) returned on `503 Service Unavailable` (`L106.I.2`).
pub const DEFAULT_MOBILE_RETRY_AFTER_SECS: u32 = 30;

const HEADER_X_API_KEY: &str = "x-api-key";
const HEADER_X_SPECULATIVE_DEPTH: &str = "x-flm-speculative-depth";
const ERROR_TYPE_MOBILE_ADMISSION_REJECTED: &str = "mobile_admission_rejected";
const DEFAULT_REJECTION_MSG: &str = "Mobile thermal or battery threshold exceeded";

/// Configurable mobile serving thermal and battery admission policy (`L106.I.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddedServerMobilePolicyDto {
    /// Minimum battery percentage.
    pub min_battery_percent: u8,
    /// Severe thermal threshold.
    pub severe_thermal_status: u8,
    /// Critical thermal threshold.
    pub critical_thermal_status: u8,
    /// `Retry-After` header seconds.
    pub retry_after_seconds: u32,
    /// Whether mDNS advertisement is enabled.
    pub enable_mdns: bool,
    /// Optional explicit user opt-in for cluster GPU DVFS pre-wake (`None` preserves the current
    /// opt-in state; strictly `false` by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_prewake_opt_in: Option<bool>,
}

impl Default for EmbeddedServerMobilePolicyDto {
    fn default() -> Self {
        Self {
            min_battery_percent: DEFAULT_MIN_BATTERY_PERCENT,
            severe_thermal_status: THERMAL_STATUS_SEVERE,
            critical_thermal_status: THERMAL_STATUS_CRITICAL,
            retry_after_seconds: DEFAULT_MOBILE_RETRY_AFTER_SECS,
            enable_mdns: true,
            gpu_prewake_opt_in: None,
        }
    }
}

/// Live thermal and battery telemetry snapshot reported by the mobile host OS (`L106.I.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MobileDeviceTelemetryDto {
    /// Host thermal status code.
    pub thermal_status: u8,
    /// Host battery level percentage.
    pub battery_percent: u8,
    /// Whether host device is plugged into power.
    pub is_plugged_in: bool,
    /// Requested speculative decoding depth.
    pub requested_speculative_depth: usize,
}

impl Default for MobileDeviceTelemetryDto {
    fn default() -> Self {
        Self {
            thermal_status: 0,
            battery_percent: 100,
            is_plugged_in: true,
            requested_speculative_depth: 4,
        }
    }
}

/// Result of evaluating [`EmbeddedServerMobilePolicyDto`] against [`MobileDeviceTelemetryDto`] (`L106.I.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MobileAdmissionDecision {
    /// Whether the request is admitted.
    pub allow_request: bool,
    /// Effective speculative decoding depth.
    pub effective_speculative_depth: usize,
    /// HTTP status code when rejected or admitted.
    pub http_status: u16,
    /// Optional `Retry-After` header seconds.
    pub retry_after_seconds: Option<u32>,
    /// Optional human-readable rejection or throttle reason.
    pub reason: Option<String>,
}

/// Evaluates the mobile serving admission policy for the given device thermal and battery telemetry (`L106.I.2`).
#[must_use]
pub fn evaluate_mobile_admission_policy(
    policy: &EmbeddedServerMobilePolicyDto,
    telemetry: &MobileDeviceTelemetryDto,
) -> MobileAdmissionDecision {
    let low_battery =
        !telemetry.is_plugged_in && telemetry.battery_percent < policy.min_battery_percent;
    if telemetry.thermal_status >= policy.critical_thermal_status || low_battery {
        let reason = if telemetry.thermal_status >= policy.critical_thermal_status {
            format!(
                "device thermal status {} >= critical threshold {}",
                telemetry.thermal_status, policy.critical_thermal_status
            )
        } else {
            format!(
                "unplugged battery {}% < minimum required {}%",
                telemetry.battery_percent, policy.min_battery_percent
            )
        };
        return MobileAdmissionDecision {
            allow_request: false,
            effective_speculative_depth: 0,
            http_status: StatusCode::SERVICE_UNAVAILABLE.as_u16(),
            retry_after_seconds: Some(policy.retry_after_seconds),
            reason: Some(reason),
        };
    }
    let severe = telemetry.thermal_status >= policy.severe_thermal_status;
    MobileAdmissionDecision {
        allow_request: true,
        effective_speculative_depth: if severe {
            0
        } else {
            telemetry.requested_speculative_depth
        },
        http_status: StatusCode::OK.as_u16(),
        retry_after_seconds: None,
        reason: severe.then(|| {
            format!(
                "device thermal status {} >= severe threshold {}; clamped speculative depth to N = 0",
                telemetry.thermal_status, policy.severe_thermal_status
            )
        }),
    }
}

#[derive(Debug, Default)]
struct MobileGuardrailState {
    policy: EmbeddedServerMobilePolicyDto,
    telemetry: MobileDeviceTelemetryDto,
    gpu_prewake_opt_in: bool,
}

static MOBILE_GUARDRAIL_STATE: OnceLock<Mutex<MobileGuardrailState>> = OnceLock::new();
static EMBEDDED_PAIRED_PEER_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn guardrail_mutex() -> &'static Mutex<MobileGuardrailState> {
    MOBILE_GUARDRAIL_STATE.get_or_init(|| Mutex::new(MobileGuardrailState::default()))
}

/// Records the live paired cluster peer count for embedded worker pre-wake gating.
pub fn set_embedded_paired_peer_count(count: usize) {
    EMBEDDED_PAIRED_PEER_COUNT.store(count, std::sync::atomic::Ordering::Relaxed);
}

/// Returns the live paired cluster peer count published by the embedded server host.
#[must_use]
pub fn embedded_paired_peer_count() -> usize {
    EMBEDDED_PAIRED_PEER_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Sets or clears the explicit user opt-in for cluster GPU DVFS pre-wake (strictly `false` by default).
pub fn set_embedded_gpu_prewake_opt_in(enabled: bool) {
    guardrail_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .gpu_prewake_opt_in = enabled;
}

/// Returns the current explicit user opt-in flag for cluster GPU DVFS pre-wake (`false` by default).
#[must_use]
pub fn embedded_gpu_prewake_opt_in() -> bool {
    guardrail_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .gpu_prewake_opt_in
}

/// Pure battery-safe evaluation for cluster GPU DVFS pre-wake.
///
/// Returns `true` ONLY when `opt_in == true`, `paired_peer_count > 0`,
/// `telemetry.is_plugged_in == true`, `telemetry.thermal_status < THERMAL_STATUS_MODERATE`, and
/// battery/thermal admission allows work.
#[must_use]
pub fn evaluate_gpu_prewake_permission(
    opt_in: bool,
    paired_peer_count: usize,
    policy: &EmbeddedServerMobilePolicyDto,
    telemetry: &MobileDeviceTelemetryDto,
) -> bool {
    if !opt_in
        || paired_peer_count == 0
        || !telemetry.is_plugged_in
        || telemetry.thermal_status >= THERMAL_STATUS_MODERATE
    {
        return false;
    }
    evaluate_mobile_admission_policy(policy, telemetry).allow_request
}

/// Whether cluster GPU pre-wake is currently permitted under the process-wide guardrail state.
///
/// Returns `true` **ONLY** when GPU pre-wake is explicitly opted in, at least one cluster peer is
/// paired (`paired_peer_count > 0`), the device is plugged into power, thermal status is strictly
/// below [`THERMAL_STATUS_MODERATE`], and mobile battery/thermal admission is allowed.
#[must_use]
pub fn is_gpu_prewake_permitted(paired_peer_count: usize) -> bool {
    let guard = guardrail_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    evaluate_gpu_prewake_permission(
        guard.gpu_prewake_opt_in,
        paired_peer_count,
        &guard.policy,
        &guard.telemetry,
    )
}

/// Configures the active [`EmbeddedServerMobilePolicyDto`] for the embedded server (`L106.I.2`).
pub fn set_embedded_server_mobile_policy(policy: EmbeddedServerMobilePolicyDto) {
    let mut guard = guardrail_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(opt_in) = policy.gpu_prewake_opt_in {
        guard.gpu_prewake_opt_in = opt_in;
    }
    guard.policy = policy;
}

/// Updates the live [`MobileDeviceTelemetryDto`] and returns the resulting [`MobileAdmissionDecision`] (`L106.I.2`).
pub fn update_embedded_server_mobile_telemetry(
    telemetry: MobileDeviceTelemetryDto,
) -> MobileAdmissionDecision {
    let mut guard = guardrail_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.telemetry = telemetry;
    evaluate_mobile_admission_policy(&guard.policy, &guard.telemetry)
}

/// Queries the current [`MobileAdmissionDecision`] from the active mobile policy and telemetry (`L106.I.2`).
#[must_use]
pub fn get_embedded_server_mobile_admission_decision() -> MobileAdmissionDecision {
    let guard = guardrail_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    evaluate_mobile_admission_policy(&guard.policy, &guard.telemetry)
}

/// Axum middleware enforcing mobile thermal/battery admission and injecting `x-flm-speculative-depth`.
pub async fn mobile_admission_and_header_middleware(req: Request, next: Next) -> Response {
    let decision = get_embedded_server_mobile_admission_decision();
    if !decision.allow_request {
        #[derive(Serialize)]
        struct MobileAdmissionErrorDetail {
            message: String,
            #[serde(rename = "type")]
            error_type: &'static str,
            effective_speculative_depth: usize,
        }

        #[derive(Serialize)]
        struct MobileAdmissionErrorEnvelope {
            error: MobileAdmissionErrorDetail,
        }

        let retry_secs = match decision.retry_after_seconds {
            Some(val) => val,
            None => DEFAULT_MOBILE_RETRY_AFTER_SECS,
        };
        let body = MobileAdmissionErrorEnvelope {
            error: MobileAdmissionErrorDetail {
                message: decision
                    .reason
                    .unwrap_or_else(|| DEFAULT_REJECTION_MSG.to_owned()),
                error_type: ERROR_TYPE_MOBILE_ADMISSION_REJECTED,
                effective_speculative_depth: decision.effective_speculative_depth,
            },
        };
        let mut resp = (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
        match HeaderValue::from_str(&retry_secs.to_string()) {
            Ok(val) => {
                resp.headers_mut().insert(header::RETRY_AFTER, val);
            }
            Err(err) => tracing::debug!(error = %err, "invalid retry-after header value"),
        }
        return resp;
    }

    let mut req = req;
    if !req.headers().contains_key(header::AUTHORIZATION)
        && let Some(api_key) = req.headers().get(HEADER_X_API_KEY).cloned()
        && let Ok(key_str) = api_key.to_str()
        && let Ok(bearer) = HeaderValue::from_str(&format!("Bearer {}", key_str.trim()))
    {
        req.headers_mut().insert(header::AUTHORIZATION, bearer);
    }

    let mut resp = next.run(req).await;
    match HeaderValue::from_str(&decision.effective_speculative_depth.to_string()) {
        Ok(val) => {
            resp.headers_mut().insert(HEADER_X_SPECULATIVE_DEPTH, val);
        }
        Err(err) => tracing::debug!(error = %err, "invalid speculative-depth header value"),
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    static PREWAKE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn gpu_prewake_is_strictly_off_by_default_and_enforces_every_battery_and_thermal_gate() {
        let _serial = PREWAKE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Reset to clean baseline and verify default is strictly `false`.
        set_embedded_gpu_prewake_opt_in(false);
        set_embedded_server_mobile_policy(EmbeddedServerMobilePolicyDto::default());
        let _baseline = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
            thermal_status: 0,
            battery_percent: 100,
            is_plugged_in: true,
            requested_speculative_depth: 4,
        });
        assert!(!embedded_gpu_prewake_opt_in());
        assert!(
            !is_gpu_prewake_permitted(0),
            "must be OFF by default for solo user"
        );
        assert!(
            !is_gpu_prewake_permitted(3),
            "must be OFF by default even with paired cluster peers + plugged in"
        );

        // Opt in: STILL forbidden for solo users (`paired_peer_count == 0`).
        set_embedded_gpu_prewake_opt_in(true);
        assert!(embedded_gpu_prewake_opt_in());
        assert!(
            !is_gpu_prewake_permitted(0),
            "must NEVER activate without paired cluster peers"
        );

        // Opted in + paired peers + plugged in + cool (thermal 0 and 1) + admitted -> allowed!
        assert!(is_gpu_prewake_permitted(1));
        let _light = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
            thermal_status: 1,
            battery_percent: 80,
            is_plugged_in: true,
            requested_speculative_depth: 4,
        });
        assert!(is_gpu_prewake_permitted(2));

        // Unplugged phone (even at 100% battery!) -> strictly forbidden!
        let _unplugged = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
            thermal_status: 0,
            battery_percent: 100,
            is_plugged_in: false,
            requested_speculative_depth: 4,
        });
        assert!(
            !is_gpu_prewake_permitted(4),
            "must NEVER activate on unplugged battery power"
        );

        // Moderate / severe / critical thermal while charging -> strictly forbidden!
        for hot_level in [
            THERMAL_STATUS_MODERATE,
            THERMAL_STATUS_SEVERE,
            THERMAL_STATUS_CRITICAL,
        ] {
            let _hot = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
                thermal_status: hot_level,
                battery_percent: 95,
                is_plugged_in: true,
                requested_speculative_depth: 4,
            });
            assert!(
                !is_gpu_prewake_permitted(2),
                "thermal level {hot_level} must block GPU pre-wake"
            );
        }

        // Admission rejected via strict critical thermal threshold (< THERMAL_STATUS_MODERATE) -> forbidden!
        set_embedded_server_mobile_policy(EmbeddedServerMobilePolicyDto {
            critical_thermal_status: 1,
            ..EmbeddedServerMobilePolicyDto::default()
        });
        let rejected = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
            thermal_status: 1,
            battery_percent: 90,
            is_plugged_in: true,
            requested_speculative_depth: 4,
        });
        assert!(!rejected.allow_request);
        assert!(!is_gpu_prewake_permitted(2));

        // Clean reset restores safe defaults.
        set_embedded_gpu_prewake_opt_in(false);
        set_embedded_server_mobile_policy(EmbeddedServerMobilePolicyDto::default());
        let _clean = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto::default());
        assert!(!is_gpu_prewake_permitted(2));

        // JSON RPC payload carrying `gpu_prewake_opt_in` flips the Rust flag end-to-end, while
        // omitting `gpu_prewake_opt_in` preserves the existing flag.
        let enable_json = r#"{"min_battery_percent":15,"severe_thermal_status":4,"critical_thermal_status":5,"retry_after_seconds":30,"enable_mdns":true,"gpu_prewake_opt_in":true}"#;
        let enable_dto: EmbeddedServerMobilePolicyDto =
            serde_json::from_str(enable_json).expect("decode enable mobile policy dto");
        set_embedded_server_mobile_policy(enable_dto);
        assert!(embedded_gpu_prewake_opt_in());
        assert!(is_gpu_prewake_permitted(1));

        let omit_json = r#"{"min_battery_percent":20,"severe_thermal_status":4,"critical_thermal_status":5,"retry_after_seconds":30,"enable_mdns":true}"#;
        let omit_dto: EmbeddedServerMobilePolicyDto =
            serde_json::from_str(omit_json).expect("decode omit mobile policy dto");
        assert_eq!(omit_dto.gpu_prewake_opt_in, None);
        set_embedded_server_mobile_policy(omit_dto);
        assert!(
            embedded_gpu_prewake_opt_in(),
            "omitted gpu_prewake_opt_in must preserve prior opt-in state"
        );

        let disable_json = r#"{"min_battery_percent":15,"severe_thermal_status":4,"critical_thermal_status":5,"retry_after_seconds":30,"enable_mdns":true,"gpu_prewake_opt_in":false}"#;
        let disable_dto: EmbeddedServerMobilePolicyDto =
            serde_json::from_str(disable_json).expect("decode disable mobile policy dto");
        set_embedded_server_mobile_policy(disable_dto);
        assert!(!embedded_gpu_prewake_opt_in());
        assert!(!is_gpu_prewake_permitted(1));
        set_embedded_server_mobile_policy(EmbeddedServerMobilePolicyDto::default());
    }
}
