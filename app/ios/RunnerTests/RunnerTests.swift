import Flutter
import Network
import UIKit
import XCTest
@testable import Runner

class RunnerTests: XCTestCase {

  func testFoldablePostureDefaultPayload() {
    let payload = FoldablePosturePlugin.defaultPayload()
    XCTAssertEqual(payload["hasHinge"] as? Bool, false)
    XCTAssertEqual(payload["status"] as? String, "unknown")
    XCTAssertTrue((payload["divisionRegions"] as? [[String: Any]])?.isEmpty ?? false)
    XCTAssertTrue((payload["occlusionRegions"] as? [[String: Any]])?.isEmpty ?? false)
    XCTAssertNil(payload["angleRad"])
  }

  func testFoldablePostureSignatureBucketsAngleJitterAndHandlesNonFiniteValues() {
    let base: [String: Any] = [
      "hasHinge": true,
      "status": "partiallyOpen",
      "angleRad": 2.35619449, // 135.0 deg
      "divisionRegions": [
        [
          "x": 437.0,
          "y": 0.0,
          "width": 16.0,
          "height": 626.0,
          "isActive": true,
          "marginTop": 0.0,
          "marginLeft": 4.0,
          "marginBottom": 0.0,
          "marginRight": 4.0,
        ]
      ],
      "occlusionRegions": [[String: Any]](),
    ]
    var microJitter = base
    microJitter["angleRad"] = 2.359 // ~135.16 deg -> same 1-degree bucket
    XCTAssertEqual(
      FoldablePosturePlugin.payloadSignature(base),
      FoldablePosturePlugin.payloadSignature(microJitter)
    )

    var twoDegreeMove = base
    twoDegreeMove["angleRad"] = 2.391 // ~137.0 deg -> different bucket
    XCTAssertNotEqual(
      FoldablePosturePlugin.payloadSignature(base),
      FoldablePosturePlugin.payloadSignature(twoDegreeMove)
    )

    var nanAngle = base
    nanAngle["angleRad"] = Double.nan
    XCTAssertFalse(FoldablePosturePlugin.payloadSignature(nanAngle).isEmpty)
  }

  func testFoldablePostureSignatureDetectsRegionAndMarginChanges() {
    let regionA: [String: Any] = [
      "x": 437.0,
      "y": 0.0,
      "width": 16.0,
      "height": 626.0,
      "isActive": true,
      "marginTop": 0.0,
      "marginLeft": 4.0,
      "marginBottom": 0.0,
      "marginRight": 4.0,
    ]
    var regionInactive = regionA
    regionInactive["isActive"] = false

    var regionWiderMargin = regionA
    regionWiderMargin["marginLeft"] = 8.0

    let sigA = FoldablePosturePlugin.payloadSignature([
      "hasHinge": true,
      "status": "partiallyOpen",
      "divisionRegions": [regionA],
      "occlusionRegions": [[String: Any]](),
    ])
    let sigInactive = FoldablePosturePlugin.payloadSignature([
      "hasHinge": true,
      "status": "partiallyOpen",
      "divisionRegions": [regionInactive],
      "occlusionRegions": [[String: Any]](),
    ])
    let sigMargin = FoldablePosturePlugin.payloadSignature([
      "hasHinge": true,
      "status": "partiallyOpen",
      "divisionRegions": [regionWiderMargin],
      "occlusionRegions": [[String: Any]](),
    ])

    XCTAssertNotEqual(sigA, sigInactive)
    XCTAssertNotEqual(sigA, sigMargin)
  }

  @MainActor
  func testSceneDelegateWindowSceneDidUpdateDoesNotThrowUnrecognizedSelector() {
    let windowScenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
    guard let scene = windowScenes.first,
          let delegate = scene.delegate as? SceneDelegate else {
      XCTFail("Expected active UIWindowScene with Runner.SceneDelegate")
      return
    }
    delegate.windowScene(
      scene,
      didUpdate: scene.coordinateSpace,
      interfaceOrientation: scene.interfaceOrientation,
      traitCollection: scene.traitCollection
    )
  }

  private func dispatchWebViewJson(_ payload: [String: Any]) throws -> [String: Any] {
    let reqData = try JSONSerialization.data(withJSONObject: payload, options: [])
    let replyData = HeadlessWebViewBridge.shared.dispatchSync(requestData: reqData)
    let raw = try JSONSerialization.jsonObject(with: replyData, options: [])
    guard let dict = raw as? [String: Any] else {
      XCTFail("Expected JSON object reply from iOS HeadlessWebViewBridge")
      return [:]
    }
    return dict
  }

  /// Verifies canonical `HostDeviceBridgePlugin` `device_info` keys, passive fractional-second
  /// ISO-8601 `calendar_list_events` without cold-start TCC popups, `device_status` simulator
  /// `battery_percent == -1` sentinel (mapped to `null` / `no_battery` in Dart/Rust), and
  /// `ios_foundation_models` availability probe (`L204.D`).
  func testHostDeviceBridgeCanonicalInfoStatusAndFoundationModels() {
    let plugin = HostDeviceBridgePlugin()

    let infoExp = expectation(description: "ios_device_info")
    plugin.handle(FlutterMethodCall(methodName: "device_info", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["os_family"] as? String, "ios")
      XCTAssertEqual(map?["manufacturer"] as? String, "Apple")
      XCTAssertEqual(map?["gpu_npu_adapter"] as? String, "metal")
      XCTAssertGreaterThanOrEqual(map?["cpu_cores"] as? Int ?? 0, 1)
      XCTAssertGreaterThan(map?["display_width_px"] as? Int ?? 0, 0)
      XCTAssertGreaterThan(map?["display_height_px"] as? Int ?? 0, 0)
      XCTAssertNotNil(map?["app_build"] as? String)
      infoExp.fulfill()
    }

    let statusExp = expectation(description: "ios_device_status")
    plugin.handle(FlutterMethodCall(methodName: "device_status", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      let battery = map?["battery_percent"] as? Int
      XCTAssertNotNil(battery)
      #if targetEnvironment(simulator)
      XCTAssertEqual(battery, -1, "Simulator must report -1 battery sentinel (no false 0% throttle)")
      #else
      if let pct = battery {
        XCTAssertTrue(pct == -1 || (0...100).contains(pct), "Unexpected battery percent: \(pct)")
      }
      #endif
      XCTAssertNotNil(map?["thermal_state"] as? String)
      statusExp.fulfill()
    }

    let calExp = expectation(description: "ios_calendar_list_events_passive")
    plugin.handle(
      FlutterMethodCall(
        methodName: "calendar_list_events",
        arguments: [
          "start_iso": "2026-12-08T00:00:00.123456Z",
          "end_iso": "2026-12-09T00:00:00.654321Z",
          "request_permission": false,
        ]
      )
    ) { raw in
      XCTAssertNotNil(raw as? [[String: Any]])
      calExp.fulfill()
    }

    let fmExp = expectation(description: "ios_foundation_models_availability")
    plugin.handle(FlutterMethodCall(methodName: "os_local_model_availability", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["runtime_kind"] as? String, "ios_foundation_models")
      let status = map?["status"] as? String ?? ""
      XCTAssertFalse(status.isEmpty)
      if status != "available", let reason = map?["unavailable_reason"] as? String {
        XCTAssertTrue(
          [
            "hardware_not_eligible",
            "system_setting_disabled",
            "model_assets_not_downloaded",
            "os_version_unsupported",
          ].contains(reason),
          "Unexpected snake_case UnavailableReason: \(reason)"
        )
      }
      fmExp.fulfill()
    }

    let healthExp = expectation(description: "ios_health_summary_passive")
    plugin.handle(
      FlutterMethodCall(
        methodName: "health_summary",
        arguments: ["request_permission": false]
      )
    ) { raw in
      // On Simulator or unauthorized device, passive poll returns HEALTH_UNAVAILABLE without a TCC prompt.
      // On an authorized physical iPhone, it returns a map with `steps`/`total_steps`.
      if let err = raw as? FlutterError {
        XCTAssertEqual(err.code, HostDeviceBridgePlugin.errorCodeHealthUnavailable)
      } else {
        XCTAssertNotNil(raw as? [String: Any])
      }
      healthExp.fulfill()
    }

    wait(for: [infoExp, statusExp, calExp, fmExp, healthExp], timeout: 5.0)
  }

  /// Verifies `exclude_share_sheet: true` preserves inbound `ferrislm://share?...` payloads across
  /// background `mobile_events_poll` ticks while still draining shortcut `intent-result` callbacks
  /// (`L204.D` Gate R).
  func testExcludeShareSheetPreservesSharePayloadAndDrainsShortcutCallback() {
    let savedPending = HostDeviceBridgePlugin.pendingAiIntents
    let savedCompleted = HostDeviceBridgePlugin.completedIntentResults
    HostDeviceBridgePlugin.pendingAiIntents.removeAll()
    HostDeviceBridgePlugin.completedIntentResults.removeAll()
    defer {
      HostDeviceBridgePlugin.pendingAiIntents = savedPending
      HostDeviceBridgePlugin.completedIntentResults = savedCompleted
    }

    guard let shareUrl = URL(string: "ferrislm://share?text=HelloFromShareSheet&instruction=summarize"),
          let callbackUrl = URL(string: "ferrislm://intent-result/int_7777?result=ShortcutDone") else {
      XCTFail("Failed constructing test ferrislm:// URLs")
      return
    }
    XCTAssertTrue(HostDeviceBridgePlugin.handleInboundUrl(shareUrl))
    XCTAssertTrue(HostDeviceBridgePlugin.handleInboundUrl(callbackUrl))

    let plugin = HostDeviceBridgePlugin()
    let bgPollExp = expectation(description: "bg_poll_exclude_share_sheet")
    plugin.handle(
      FlutterMethodCall(
        methodName: "mobile_events_poll",
        arguments: ["drain": true, "exclude_share_sheet": true]
      )
    ) { raw in
      let map = raw as? [String: Any]
      let pending = map?["pending_ai_intents"] as? [[String: Any]] ?? []
      let completed = map?["completed_intent_results"] as? [[String: Any]] ?? []
      XCTAssertTrue(pending.isEmpty, "Background poll with exclude_share_sheet must not drain share payloads")
      XCTAssertEqual(completed.count, 1)
      XCTAssertEqual(completed.first?["intent_id"] as? String, "int_7777")
      XCTAssertEqual(completed.first?["tainted"] as? Bool, true)
      bgPollExp.fulfill()
    }
    wait(for: [bgPollExp], timeout: 5.0)

    let shareDrainExp = expectation(description: "drain_share_sheet_intents")
    plugin.handle(
      FlutterMethodCall(
        methodName: "mobile_events_poll",
        arguments: ["drain_share_only": true]
      )
    ) { raw in
      let map = raw as? [String: Any]
      let pending = map?["pending_ai_intents"] as? [[String: Any]] ?? []
      XCTAssertEqual(pending.count, 1, "Preserved share payload must still be present for ShareIntakeSheet")
      XCTAssertEqual(pending.first?["kind"] as? String, "share_sheet_payload")
      XCTAssertEqual(pending.first?["selected_text"] as? String, "HelloFromShareSheet")
      XCTAssertEqual(pending.first?["tainted"] as? Bool, true)
      shareDrainExp.fulfill()
    }
    wait(for: [shareDrainExp], timeout: 5.0)
  }

  /// Verifies `ios_live_activity` start/update/end lifecycle state tracking (`L204.D`).
  func testIosLiveActivityLifecycle() {
    let savedActivities = HostDeviceBridgePlugin.liveActivities
    HostDeviceBridgePlugin.liveActivities.removeAll()
    defer { HostDeviceBridgePlugin.liveActivities = savedActivities }

    let plugin = HostDeviceBridgePlugin()
    let startExp = expectation(description: "live_activity_start")
    plugin.handle(
      FlutterMethodCall(
        methodName: "ios_live_activity",
        arguments: [
          "activity_id": "xctest_la_1",
          "operation": "start",
          "title": "Generating",
          "progress": 0.25,
        ]
      )
    ) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["activity_id"] as? String, "xctest_la_1")
      XCTAssertEqual(map?["active"] as? Bool, true)
      startExp.fulfill()
    }
    wait(for: [startExp], timeout: 5.0)

    let endExp = expectation(description: "live_activity_end")
    plugin.handle(
      FlutterMethodCall(
        methodName: "ios_live_activity",
        arguments: [
          "activity_id": "xctest_la_1",
          "operation": "end",
          "title": "Done",
          "progress": 1.0,
        ]
      )
    ) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["active"] as? Bool, false)
      endExp.fulfill()
    }
    wait(for: [endExp], timeout: 5.0)
  }

  /// Verifies iOS `HeadlessWebViewBridge` blocks external subresource fetches via
  /// `WKContentRuleList` (`allow_external_navigation: false`), permits local loopback HTTP via
  /// `NSAllowsLocalNetworking`, and executes click JS (`L204.D`).
  func testHeadlessIosWebViewSsrfBlockAndLoopbackHttp() throws {
    let ats = Bundle.main.object(forInfoDictionaryKey: "NSAppTransportSecurity") as? [String: Any]
    XCTAssertEqual(ats?["NSAllowsLocalNetworking"] as? Bool, true, "Info.plist must set NSAllowsLocalNetworking=true")

    // Spin up a tiny loopback HTTP server on 127.0.0.1 with CORS enabled so ATS allows it
    // (NSAllowsLocalNetworking=true) and only WKContentRuleList blocks unauthorized subresource fetches.
    let params = NWParameters.tcp
    params.requiredInterfaceType = .loopback
    let listener = try NWListener(using: params, on: .any)
    let readyExp = expectation(description: "loopback_listener_ready")
    var boundPort: UInt16 = 0
    listener.stateUpdateHandler = { state in
      if case .ready = state, let port = listener.port?.rawValue {
        boundPort = port
        readyExp.fulfill()
      }
    }
    let body = "<!DOCTYPE html><html><head><title>LoopbackOK</title></head><body><h1>LOOPBACK_ALIVE</h1></body></html>"
    let response =
      "HTTP/1.1 200 OK\r\n"
      + "Content-Type: text/html; charset=utf-8\r\n"
      + "Access-Control-Allow-Origin: *\r\n"
      + "Content-Length: \(body.utf8.count)\r\n"
      + "Connection: close\r\n\r\n"
      + body
    listener.newConnectionHandler = { conn in
      conn.start(queue: .global(qos: .userInitiated))
      conn.receive(minimumIncompleteLength: 1, maximumLength: 4096) { _, _, _, _ in
        conn.send(content: Data(response.utf8), completion: .contentProcessed { _ in
          conn.cancel()
        })
      }
    }
    listener.start(queue: .global(qos: .userInitiated))
    defer { listener.cancel() }
    wait(for: [readyExp], timeout: 5.0)
    XCTAssertGreaterThan(boundPort, 0)

    let sessionId = "ios_ssrf_\(UUID().uuidString)"
    defer {
      _ = try? dispatchWebViewJson([
        "action": "close_session",
        "session_id": sessionId,
        "allow_external_navigation": false,
      ])
    }

    let html = """
      <!DOCTYPE html>
      <html>
      <head><meta charset="UTF-8"><title>iOS SSRF Check</title></head>
      <body>
        <div id="status">pending</div>
        <button id="inc">Inc</button>
        <span id="count">0</span>
        <script>
          document.getElementById('inc').addEventListener('click', () => {
            document.getElementById('count').textContent = '1';
          });
          fetch('http://127.0.0.1:\(boundPort)/probe')
            .then(() => { document.getElementById('status').textContent = 'leaked'; })
            .catch(() => { document.getElementById('status').textContent = 'blocked'; });
        </script>
      </body>
      </html>
      """
    let loaded = try dispatchWebViewJson([
      "action": "load_html",
      "session_id": sessionId,
      "html": html,
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(loaded["ok"] as? Bool, true, "iOS load_html failed: \(loaded)")

    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.4))
    let clicked = try dispatchWebViewJson([
      "action": "click",
      "session_id": sessionId,
      "selector": "#inc",
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(clicked["ok"] as? Bool, true, "iOS click failed: \(clicked)")
    let text = clicked["visible_text_summary"] as? String ?? ""
    XCTAssertTrue(text.contains("blocked"), "iOS WKContentRuleList must block subresource fetch: \(text)")
    XCTAssertTrue(text.contains("1"), "iOS WKWebView click script must update #count to 1: \(text)")

    let loopbackSession = "ios_loopback_\(UUID().uuidString)"
    defer {
      _ = try? dispatchWebViewJson([
        "action": "close_session",
        "session_id": loopbackSession,
        "allow_external_navigation": false,
      ])
    }
    let nav = try dispatchWebViewJson([
      "action": "navigate",
      "session_id": loopbackSession,
      "url": "http://127.0.0.1:\(boundPort)/",
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(nav["ok"] as? Bool, true, "Loopback HTTP navigate failed: \(nav)")
    let loopText = nav["visible_text_summary"] as? String ?? ""
    XCTAssertTrue(loopText.contains("LOOPBACK_ALIVE"), "Loopback page body missing: \(loopText)")
  }
}
