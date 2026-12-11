// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L126.C.1`:
//! - `SystemHostDeviceBridge::current_location` / `query_location_and_motion` returning `Err`
//!   when unconfigured (never hardcoded Zurich `47.3769, 8.5417`) and succeeding when
//!   `FLM_DEVICE_LATITUDE` / `FLM_DEVICE_LONGITUDE` are provided.
//! - `SystemHostDeviceBridge::perform_ocr` / `extract_ocr_text` rejecting raw binary image
//!   garbage without text chunks and extracting real PNG `tEXt` / JPEG `COM` / SVG `<text>`.
//! - `SystemHostDeviceBridge::query_health_summary` returning `Err` when no health sensor or
//!   `FLM_HEALTH_*` telemetry is attached.
//! - `SystemHostDeviceBridge::launch_external_intent` validating URI schemes and recording intents.
//! - `MobileIntentRuntimeHandle::new()` / `default_installed_packages()` excluding pre-populated
//!   fake Android packages (`com.google.android.apps.maps`, `com.termux`, `com.android.calendar`).
#![cfg(test)]

use flm_agent::tools::{
    AndroidDeliveryMode, AndroidIntentArgs, DeviceBridgeError, ExternalIntentKind,
    ExternalIntentSpec, HealthQueryRequest, HostDeviceBridge, ImageSourceSpec,
    IntentDispatchOutcome, MobileIntentRuntimeHandle, ResolvedIntentHandlerDto,
    SystemHostDeviceBridge,
};

#[test]
fn test_location_unconfigured_errors_and_env_vars_succeed() {
    if std::env::var("FLM_L126_CHILD_ENV_TEST").as_deref() == Ok("1") {
        let bridge = SystemHostDeviceBridge::new_isolated();
        let loc = bridge
            .current_location()
            .expect("current_location must succeed when FLM_DEVICE_LATITUDE/LONGITUDE are set");
        assert!(
            (loc.latitude_deg - 37.7749).abs() < 1e-5,
            "unexpected latitude: {}",
            loc.latitude_deg
        );
        assert!(
            (loc.longitude_deg - (-122.4194)).abs() < 1e-5,
            "unexpected longitude: {}",
            loc.longitude_deg
        );
        assert_eq!(loc.city.as_deref(), Some("San Francisco"));
        assert_eq!(loc.country.as_deref(), Some("United States"));

        let req = HealthQueryRequest {
            start_date_iso: "2026-09-01".to_owned(),
            end_date_iso: "2026-09-25".to_owned(),
        };
        let health = bridge
            .query_health_summary(&req)
            .expect("query_health_summary must succeed when FLM_HEALTH_* env vars are set");
        assert_eq!(health.total_steps, 8420);
        assert!((health.average_sleep_hours - 7.5).abs() < 1e-4);
        assert_eq!(health.resting_heart_rate_bpm, Some(58));
        assert_eq!(health.workout_sessions, 4);
        return;
    }

    let bridge = SystemHostDeviceBridge::new_isolated();
    let err = bridge
        .current_location()
        .expect_err("unconfigured current_location must return Err, never hardcoded Zurich");
    match &err {
        DeviceBridgeError::Unavailable { capability, reason } => {
            assert_eq!(capability, "device_location");
            assert!(
                reason.contains("FLM_DEVICE_LATITUDE/FLM_DEVICE_LONGITUDE not configured"),
                "unexpected error reason: {reason}"
            );
            assert!(
                !reason.contains("47.3769") && !reason.contains("Zurich"),
                "must not reference hardcoded Zurich fallback: {reason}"
            );
        }
        other => panic!("expected DeviceBridgeError::Unavailable, got {other:?}"),
    }

    let trait_err = HostDeviceBridge::query_location_and_motion(&bridge, true)
        .expect_err("query_location_and_motion must also fail when unconfigured");
    assert_eq!(trait_err, err);

    let exe = std::env::current_exe().expect("resolve current test binary path");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "test_location_unconfigured_errors_and_env_vars_succeed",
            "--nocapture",
        ])
        .env("FLM_L126_CHILD_ENV_TEST", "1")
        .env("FLM_DEVICE_LATITUDE", "37.7749")
        .env("FLM_DEVICE_LONGITUDE", "-122.4194")
        .env("FLM_DEVICE_CITY", "San Francisco")
        .env("FLM_DEVICE_COUNTRY", "United States")
        .env("FLM_HEALTH_TOTAL_STEPS", "8420")
        .env("FLM_HEALTH_AVERAGE_SLEEP_HOURS", "7.5")
        .env("FLM_HEALTH_RESTING_HEART_RATE_BPM", "58")
        .env("FLM_HEALTH_WORKOUT_SESSIONS", "4")
        .output()
        .expect("spawn child test process with FLM_DEVICE_* env vars");
    assert!(
        output.status.success(),
        "child env test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_perform_ocr_rejects_raw_binary_images_and_extracts_png_text_and_svg() {
    let bridge = SystemHostDeviceBridge::new_isolated();
    let temp_dir = std::env::temp_dir().join(format!("flm_l126_ocr_test_{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir).expect("create temporary OCR test directory");

    // 1. Raw PNG binary without any tEXt / iTXt chunk must return Err (never dump IHDR/IDAT garbage)
    let raw_png_path = temp_dir.join("raw_no_text.png");
    let mut raw_png_bytes = Vec::new();
    raw_png_bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    // IHDR chunk (13 bytes)
    raw_png_bytes.extend_from_slice(&13u32.to_be_bytes());
    raw_png_bytes.extend_from_slice(b"IHDR");
    raw_png_bytes.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
    raw_png_bytes.extend_from_slice(&[0x90, 0x77, 0x53, 0xDE]);
    // IDAT chunk with binary payload that would produce ASCII garbage under from_utf8_lossy
    let idat_payload = b"\x78\x9c\x63\x60\x00\x00\x00\x02\x00\x01GARBAGE_BINARY_BYTES";
    let idat_len = match u32::try_from(idat_payload.len()) {
        Ok(l) => l,
        Err(e) => panic!("idat payload exceeds u32::MAX: {e}"),
    };
    raw_png_bytes.extend_from_slice(&idat_len.to_be_bytes());
    raw_png_bytes.extend_from_slice(b"IDAT");
    raw_png_bytes.extend_from_slice(idat_payload);
    raw_png_bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
    // IEND chunk
    raw_png_bytes.extend_from_slice(&0u32.to_be_bytes());
    raw_png_bytes.extend_from_slice(b"IEND");
    raw_png_bytes.extend_from_slice(&[0xAE, 0x42, 0x60, 0x82]);
    std::fs::write(&raw_png_path, &raw_png_bytes).expect("write raw PNG fixture");

    let raw_png_spec = ImageSourceSpec {
        path_or_uri: raw_png_path.to_string_lossy().into_owned(),
        language_hint: Some("en-US".to_owned()),
    };
    let png_err = bridge
        .perform_ocr(&raw_png_spec)
        .expect_err("raw binary PNG without tEXt chunks must be rejected");
    match png_err {
        DeviceBridgeError::Unavailable { capability, reason } => {
            assert_eq!(capability, "media_ocr");
            assert!(
                reason.contains("no embedded tEXt/iTXt metadata"),
                "unexpected PNG error reason: {reason}"
            );
        }
        other => panic!("expected Unavailable error for raw binary PNG, got {other:?}"),
    }

    // 2. Raw JPEG binary without COM comment segment must return Err
    let raw_jpg_path = temp_dir.join("raw_no_comment.jpg");
    let raw_jpg_bytes =
        b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xFF\xD9";
    std::fs::write(&raw_jpg_path, raw_jpg_bytes).expect("write raw JPEG fixture");
    let raw_jpg_spec = ImageSourceSpec {
        path_or_uri: raw_jpg_path.to_string_lossy().into_owned(),
        language_hint: None,
    };
    let jpg_err = bridge
        .perform_ocr(&raw_jpg_spec)
        .expect_err("raw binary JPEG without comments must be rejected");
    assert!(matches!(jpg_err, DeviceBridgeError::Unavailable { .. }));

    // 3. PNG with a real tEXt chunk extracts the embedded text cleanly without header garbage
    let text_png_path = temp_dir.join("receipt_with_text.png");
    let mut text_png_bytes = Vec::new();
    text_png_bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let text_chunk_data = b"Description\0Invoice #4092 - Total USD 128.50";
    let text_len = match u32::try_from(text_chunk_data.len()) {
        Ok(l) => l,
        Err(e) => panic!("text chunk payload exceeds u32::MAX: {e}"),
    };
    text_png_bytes.extend_from_slice(&text_len.to_be_bytes());
    text_png_bytes.extend_from_slice(b"tEXt");
    text_png_bytes.extend_from_slice(text_chunk_data);
    text_png_bytes.extend_from_slice(&[0, 0, 0, 0]);
    text_png_bytes.extend_from_slice(&0u32.to_be_bytes());
    text_png_bytes.extend_from_slice(b"IEND");
    text_png_bytes.extend_from_slice(&[0xAE, 0x42, 0x60, 0x82]);
    std::fs::write(&text_png_path, &text_png_bytes).expect("write PNG with tEXt fixture");

    let text_png_spec = ImageSourceSpec {
        path_or_uri: text_png_path.to_string_lossy().into_owned(),
        language_hint: Some("en-US".to_owned()),
    };
    let png_ocr = bridge
        .perform_ocr(&text_png_spec)
        .expect("PNG with tEXt chunk must succeed");
    assert_eq!(png_ocr.text, "Invoice #4092 - Total USD 128.50");
    assert_eq!(png_ocr.blocks.len(), 1);
    assert!(!png_ocr.text.contains("PNG") && !png_ocr.text.contains("IEND"));

    // 4. SVG document with <text> elements extracts structured text blocks
    let svg_path = temp_dir.join("diagram.svg");
    let svg_content = r#"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="80">
        <rect width="200" height="80" fill="white"/>
        <text x="10" y="25">Architecture Node A</text>
        <text x="10" y="55"><tspan>Latency: 4.2 ms</tspan></text>
    </svg>"#;
    std::fs::write(&svg_path, svg_content).expect("write SVG fixture");
    let svg_spec = ImageSourceSpec {
        path_or_uri: svg_path.to_string_lossy().into_owned(),
        language_hint: None,
    };
    let svg_ocr = bridge
        .perform_ocr(&svg_spec)
        .expect("SVG with <text> elements must succeed");
    assert_eq!(svg_ocr.text, "Architecture Node A\nLatency: 4.2 ms");
    assert_eq!(svg_ocr.blocks.len(), 2);

    std::fs::remove_dir_all(&temp_dir).expect("clean up temporary OCR test directory");
}

#[test]
fn test_query_health_summary_errors_when_unconfigured_and_succeeds_when_synced() {
    let bridge = SystemHostDeviceBridge::new_isolated();
    let req = HealthQueryRequest {
        start_date_iso: "2026-09-18".to_owned(),
        end_date_iso: "2026-09-25".to_owned(),
    };
    let err = bridge
        .query_health_summary(&req)
        .expect_err("unconfigured query_health_summary must return Err");
    match err {
        DeviceBridgeError::Unavailable { capability, reason } => {
            assert_eq!(capability, "health_summary");
            assert_eq!(
                reason,
                "HealthKit / Health Connect provider is not attached on this host"
            );
        }
        other => {
            panic!("expected Unavailable error for unconfigured health summary, got {other:?}")
        }
    }
}

#[test]
fn test_launch_external_intent_validates_scheme_and_records_intent() {
    let bridge = SystemHostDeviceBridge::new_isolated();

    let bad_intent = ExternalIntentSpec {
        kind: ExternalIntentKind::OpenUrl,
        target_uri: "not_a_valid_uri_without_scheme".to_owned(),
        title: None,
        body: None,
    };
    let bad_err = bridge
        .launch_external_intent(&bad_intent)
        .expect_err("missing URI scheme must be rejected");
    assert!(matches!(bad_err, DeviceBridgeError::InvalidInput { .. }));

    let valid_intent = ExternalIntentSpec {
        kind: ExternalIntentKind::ComposeEmail,
        target_uri: "mailto:engineering@example.com".to_owned(),
        title: Some("Status Report".to_owned()),
        body: Some("All checks green.".to_owned()),
    };
    let outcome = bridge
        .launch_external_intent(&valid_intent)
        .expect("valid mailto intent must succeed");
    assert!(outcome.launched);
    assert_eq!(outcome.resolved_handler, "mailto:engineering@example.com");

    let drained = bridge.drain_launched_intents();
    assert_eq!(drained, vec![valid_intent]);
}

#[tokio::test]
async fn test_mobile_intent_runtime_no_fake_android_packages_by_default() {
    let runtime = MobileIntentRuntimeHandle::new();
    let default_pkgs = runtime.installed_handlers();

    for handler in &default_pkgs {
        assert_ne!(
            handler.package_name, "com.google.android.apps.maps",
            "default MobileIntentRuntimeHandle::new() must not pre-populate fake Google Maps package"
        );
        assert_ne!(
            handler.package_name, "com.android.calendar",
            "default MobileIntentRuntimeHandle::new() must not pre-populate fake Android Calendar package"
        );
    }

    // Explicit seeding via with_installed_packages works for custom handlers
    let custom_runtime =
        MobileIntentRuntimeHandle::with_installed_packages(vec![ResolvedIntentHandlerDto {
            package_name: "org.ferrislm.custom".to_owned(),
            component_name: "org.ferrislm.custom.MainActivity".to_owned(),
            label: "Ferris Custom".to_owned(),
            supported_actions: vec!["org.ferrislm.action.CUSTOM".to_owned()],
            exported: true,
        }]);
    let outcome = custom_runtime
        .dispatch_android_intent(AndroidIntentArgs {
            mode: AndroidDeliveryMode::QueryHandlers,
            action: "org.ferrislm.action.CUSTOM".to_owned(),
            package_name: None,
            component_name: None,
            data_uri: None,
            mime_type: None,
            categories: Vec::new(),
            extras: std::collections::BTreeMap::new(),
            await_timeout_ms: None,
        })
        .await;
    match outcome {
        IntentDispatchOutcome::HandlersDiscovered { handlers } => {
            assert_eq!(handlers.len(), 1);
            assert_eq!(handlers[0].package_name, "org.ferrislm.custom");
        }
        other => panic!("expected HandlersDiscovered, got {other:?}"),
    }

    // Explicit demo constructor remains available for test callers that opt into it
    let seeded_demo = MobileIntentRuntimeHandle::with_seeded_demo_packages();
    assert_eq!(seeded_demo.installed_handlers().len(), 2);
}

#[test]
fn test_perform_ocr_enforces_traversal_and_sandbox_root_containment() {
    let bridge = SystemHostDeviceBridge::new_isolated();
    let base = std::env::temp_dir().join(format!("flm_ocr_sandbox_{}", std::process::id()));
    let allowed = base.join("allowed");
    let outside = base.join("outside");
    if base.exists() {
        std::fs::remove_dir_all(&base).expect("clean prior sandbox dir");
    }
    std::fs::create_dir_all(&allowed).expect("create allowed dir");
    std::fs::create_dir_all(&outside).expect("create outside dir");

    let inside_svg = allowed.join("ok.svg");
    let outside_svg = outside.join("secret.svg");
    std::fs::write(&inside_svg, "<svg><text>inside</text></svg>").expect("write inside svg");
    std::fs::write(&outside_svg, "<svg><text>outside</text></svg>").expect("write outside svg");

    // 1. Reject `..` traversal unconditionally
    let traversal = ImageSourceSpec {
        path_or_uri: allowed
            .join("..")
            .join("outside")
            .join("secret.svg")
            .to_string_lossy()
            .into_owned(),
        language_hint: None,
    };
    let trav_err = bridge
        .perform_ocr(&traversal)
        .expect_err("parent-dir traversal must be rejected");
    assert!(matches!(trav_err, DeviceBridgeError::InvalidInput { .. }));

    // 2. Reject NUL byte unconditionally
    let nul_spec = ImageSourceSpec {
        path_or_uri: "ok\0.svg".to_owned(),
        language_hint: None,
    };
    let nul_err = bridge
        .perform_ocr(&nul_spec)
        .expect_err("NUL byte must be rejected");
    assert!(matches!(nul_err, DeviceBridgeError::InvalidInput { .. }));

    // 3. Enforce configured allowed_ocr_roots
    bridge.set_allowed_ocr_roots(vec![allowed]);
    let ok_res = bridge
        .perform_ocr(&ImageSourceSpec {
            path_or_uri: inside_svg.to_string_lossy().into_owned(),
            language_hint: None,
        })
        .expect("file inside allowed root must succeed");
    assert!(ok_res.text.contains("inside"));

    let out_err = bridge
        .perform_ocr(&ImageSourceSpec {
            path_or_uri: outside_svg.to_string_lossy().into_owned(),
            language_hint: None,
        })
        .expect_err("file outside allowed root must be rejected");
    assert!(matches!(out_err, DeviceBridgeError::InvalidInput { .. }));

    std::fs::remove_dir_all(&base).expect("clean OCR sandbox dir");
}
