import Cocoa
import Darwin
import FlutterMacOS
import Network
import XCTest

@testable import ferrislm_app

class RunnerTests: XCTestCase {

  private func dispatchJson(_ payload: [String: Any]) throws -> [String: Any] {
    let reqData = try JSONSerialization.data(withJSONObject: payload, options: [])
    let replyData = HeadlessWebViewBridge.shared.dispatchSync(requestData: reqData)
    let raw = try JSONSerialization.jsonObject(with: replyData, options: [])
    guard let dict = raw as? [String: Any] else {
      XCTFail("Expected JSON object reply from HeadlessWebViewBridge")
      return [:]
    }
    return dict
  }

  /// Verifies that the bundled `libflm_ffi.dylib` exports `flm_ffi_register_native_webview_bridge`
  /// and that `HeadlessWebViewBridge.register()` binds without error on macOS (`L188.G`).
  func testNativeWebViewBridgeRegistersWithBundledFfi() {
    HeadlessWebViewBridge.register()
    let symName = "flm_ffi_register_native_webview_bridge"
    let inProcess = dlsym(UnsafeMutableRawPointer(bitPattern: -2), symName)
    var resolved = inProcess != nil
    if !resolved, let fwPath = Bundle.main.privateFrameworksPath {
      let dylibPath = (fwPath as NSString).appendingPathComponent("libflm_ffi.dylib")
      if let handle = dlopen(dylibPath, RTLD_NOW | RTLD_GLOBAL), dlsym(handle, symName) != nil {
        resolved = true
      }
    }
    XCTAssertTrue(resolved, "Bundled libflm_ffi.dylib must export \(symName)")
  }

  /// Verifies real macOS `WKWebView` JS execution: navigating to a workspace page whose path
  /// contains spaces (matching `Application Support/ferrislm`), clicking `#inc`, and observing
  /// the inline script mutate `#count` from `0` to `1` (`L188.G`).
  func testHeadlessMacWebViewExecutesClickScript() throws {
    let tempRoot = FileManager.default.temporaryDirectory
      .appendingPathComponent("flm space workspace \(UUID().uuidString)", isDirectory: true)
    let pageDir = tempRoot.appendingPathComponent("l173_web", isDirectory: true)
    try FileManager.default.createDirectory(at: pageDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempRoot) }

    let html = """
      <!DOCTYPE html>
      <html lang="en">
      <head><meta charset="UTF-8"><title>Ferris Browser</title></head>
      <body>
        <h1>Ferris Browser</h1>
        <button id="inc">Increment</button>
        <span id="count">0</span>
        <script>
          let n = 0;
          document.getElementById('inc').addEventListener('click', () => {
            n += 1;
            document.getElementById('count').textContent = String(n);
          });
        </script>
      </body>
      </html>
      """
    let htmlUrl = pageDir.appendingPathComponent("index.html")
    try html.write(to: htmlUrl, atomically: true, encoding: .utf8)

    let sessionId = "macos_xctest_\(UUID().uuidString)"
    defer {
      _ = try? dispatchJson([
        "action": "close_session",
        "session_id": sessionId,
        "allow_external_navigation": false,
      ])
    }

    let nav = try dispatchJson([
      "action": "navigate",
      "session_id": sessionId,
      "url": "l173_web/index.html",
      "file_path": htmlUrl.path,
      "workspace_root": tempRoot.path,
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(nav["ok"] as? Bool, true, "navigate failed: \(nav)")
    XCTAssertEqual(nav["title"] as? String, "Ferris Browser")
    let beforeText = nav["visible_text_summary"] as? String ?? ""
    XCTAssertTrue(beforeText.contains("Ferris Browser"), "missing h1 before click: \(beforeText)")
    XCTAssertTrue(beforeText.contains("0"), "missing initial count 0: \(beforeText)")

    let clicked = try dispatchJson([
      "action": "click",
      "session_id": sessionId,
      "selector": "#inc",
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(clicked["ok"] as? Bool, true, "click failed: \(clicked)")
    let afterText = clicked["visible_text_summary"] as? String ?? ""
    XCTAssertTrue(afterText.contains("1"), "click script did not increment count to 1: \(afterText)")

    let snap = try dispatchJson([
      "action": "snapshot",
      "session_id": sessionId,
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(snap["ok"] as? Bool, true, "snapshot failed: \(snap)")
    let snapText = snap["visible_text_summary"] as? String ?? ""
    XCTAssertTrue(snapText.contains("1"), "snapshot did not persist count 1: \(snapText)")
  }

  /// Verifies `HostDeviceBridgePlugin` on macOS emits canonical `HostDeviceInfo` wire keys,
  /// parses fractional-second ISO-8601 strings without cold-start TCC prompts, and reports
  /// `macos_foundation_models` availability cleanly (`L204.B`).
  func testHostDeviceBridgePluginCanonicalDeviceInfoAndTelemetry() {
    let plugin = HostDeviceBridgePlugin()

    let infoExp = expectation(description: "device_info")
    plugin.handle(FlutterMethodCall(methodName: "device_info", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["os_family"] as? String, "macos")
      XCTAssertEqual(map?["manufacturer"] as? String, "Apple")
      XCTAssertEqual(map?["gpu_npu_adapter"] as? String, "metal")
      XCTAssertGreaterThanOrEqual(map?["cpu_cores"] as? Int ?? 0, 1)
      XCTAssertGreaterThan(map?["display_width_px"] as? Int ?? 0, 0)
      XCTAssertGreaterThan(map?["display_height_px"] as? Int ?? 0, 0)
      XCTAssertNotNil(map?["app_build"] as? String)
      infoExp.fulfill()
    }

    let calExp = expectation(description: "calendar_list_events_passive")
    plugin.handle(
      FlutterMethodCall(
        methodName: "calendar_list_events",
        arguments: [
          "start_iso": "2026-12-05T00:00:00.123456Z",
          "end_iso": "2026-12-06T00:00:00.654321Z",
          "request_permission": false,
        ]
      )
    ) { raw in
      XCTAssertNotNil(raw as? [[String: Any]])
      calExp.fulfill()
    }

    let osModelExp = expectation(description: "os_local_model_availability")
    plugin.handle(FlutterMethodCall(methodName: "os_local_model_availability", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["runtime_kind"] as? String, "macos_foundation_models")
      XCTAssertNotNil(map?["status"] as? String)
      osModelExp.fulfill()
    }

    let statusExp = expectation(description: "device_status")
    plugin.handle(FlutterMethodCall(methodName: "device_status", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      let battery = map?["battery_percent"] as? Int
      XCTAssertNotNil(battery)
      if let pct = battery {
        XCTAssertTrue(pct == -1 || (0...100).contains(pct), "Unexpected macOS battery percent: \(pct)")
      }
      XCTAssertNotNil(map?["thermal_state"] as? String)
      XCTAssertGreaterThan(map?["available_ram_bytes"] as? Int64 ?? 0, 0)
      XCTAssertGreaterThan(map?["free_storage_bytes"] as? Int64 ?? 0, 0)
      statusExp.fulfill()
    }

    wait(for: [infoExp, calExp, osModelExp, statusExp], timeout: 5.0)
  }

  /// Verifies `WKContentRuleList` subresource SSRF blocking (`allow_external_navigation: false`),
  /// `NSAllowsLocalNetworking` loopback HTTP loads, and offscreen `WKWebView.takeSnapshot` PNG
  /// capture (`window.alphaValue = 0.01`) (`L204.C` Gate R).
  func testHeadlessMacWebViewBlocksExternalFetchAndCapturesScreenshot() throws {
    // Live loopback HTTP probe with CORS enabled: ATS allows 127.0.0.1 (NSAllowsLocalNetworking=true),
    // so only `WKContentRuleList` blocks subresource `fetch()` inside an offline `load_html` page.
    let params = NWParameters.tcp
    params.requiredInterfaceType = .loopback
    let listener = try NWListener(using: params, on: .any)
    let readyExp = expectation(description: "macos_loopback_ready")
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

    let sessionId = "macos_ssrf_\(UUID().uuidString)"
    defer {
      _ = try? dispatchJson([
        "action": "close_session",
        "session_id": sessionId,
        "allow_external_navigation": false,
      ])
    }

    let html = """
      <!DOCTYPE html>
      <html>
      <head><meta charset="UTF-8"><title>SSRF Check</title></head>
      <body>
        <div id="status">pending</div>
        <script>
          fetch('http://127.0.0.1:\(boundPort)/probe')
            .then(() => { document.getElementById('status').textContent = 'leaked'; })
            .catch(() => { document.getElementById('status').textContent = 'blocked'; });
        </script>
      </body>
      </html>
      """

    let loaded = try dispatchJson([
      "action": "load_html",
      "session_id": sessionId,
      "html": html,
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(loaded["ok"] as? Bool, true, "load_html failed: \(loaded)")

    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.35))
    let snap = try dispatchJson([
      "action": "snapshot",
      "session_id": sessionId,
      "allow_external_navigation": false,
    ])
    let text = snap["visible_text_summary"] as? String ?? ""
    XCTAssertTrue(text.contains("blocked"), "subresource fetch must be blocked by WKContentRuleList: \(text)")

    let shot = try dispatchJson([
      "action": "screenshot",
      "session_id": sessionId,
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(shot["ok"] as? Bool, true, "screenshot failed: \(shot)")
    let dataUrl = shot["screenshot_data_url"] as? String ?? ""
    XCTAssertTrue(dataUrl.hasPrefix("data:image/png;base64,"), "unexpected screenshot url: \(dataUrl.prefix(40))")
    XCTAssertGreaterThan(dataUrl.count, 100)

    // Verify explicit loopback HTTP navigation succeeds under NSAllowsLocalNetworking.
    let loopbackSession = "macos_loopback_\(UUID().uuidString)"
    defer {
      _ = try? dispatchJson([
        "action": "close_session",
        "session_id": loopbackSession,
        "allow_external_navigation": false,
      ])
    }
    let nav = try dispatchJson([
      "action": "navigate",
      "session_id": loopbackSession,
      "url": "http://127.0.0.1:\(boundPort)/",
      "allow_external_navigation": false,
    ])
    XCTAssertEqual(nav["ok"] as? Bool, true, "loopback HTTP navigate failed: \(nav)")
    let loopText = nav["visible_text_summary"] as? String ?? ""
    XCTAssertTrue(loopText.contains("LOOPBACK_ALIVE"), "missing loopback body: \(loopText)")
  }

  /// Verifies Vision `VNRecognizeTextRequest` (`media_ocr`), `StorageAccessPlugin` bookmark
  /// persistence across restart, and `os_local_model_stream` availability/streaming (`L204.C`).
  func testVisionOcrStorageAccessBookmarksAndFoundationModels() throws {
    // 1. Render a high-contrast PNG with "FERRIS 2026" and run real Apple Vision OCR.
    let tempDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("flm_l204c_\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }

    let pngUrl = tempDir.appendingPathComponent("ocr_probe.png")
    let size = NSSize(width: 480, height: 140)
    let image = NSImage(size: size)
    image.lockFocus()
    NSColor.white.setFill()
    NSRect(origin: .zero, size: size).fill()
    let attrs: [NSAttributedString.Key: Any] = [
      .font: NSFont.boldSystemFont(ofSize: 64),
      .foregroundColor: NSColor.black,
    ]
    NSString(string: "FERRIS 2026").draw(at: NSPoint(x: 36, y: 34), withAttributes: attrs)
    image.unlockFocus()
    guard let tiff = image.tiffRepresentation,
          let rep = NSBitmapImageRep(data: tiff),
          let pngData = rep.representation(using: .png, properties: [:]) else {
      XCTFail("Failed to encode Vision OCR probe PNG")
      return
    }
    try pngData.write(to: pngUrl)

    let plugin = HostDeviceBridgePlugin()
    let ocrExp = expectation(description: "vision_media_ocr")
    plugin.handle(
      FlutterMethodCall(methodName: "media_ocr", arguments: ["path_or_uri": pngUrl.path])
    ) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["engine_name"] as? String, "VNRecognizeTextRequest", "OCR reply: \(String(describing: raw))")
      let recognized = (map?["text"] as? String ?? "").uppercased()
      XCTAssertTrue(recognized.contains("FERRIS"), "Vision OCR missed 'FERRIS': \(recognized)")
      ocrExp.fulfill()
    }
    wait(for: [ocrExp], timeout: 10.0)

    // 2. Verify StorageAccessPlugin bookmark grant -> simulated restart restore -> release.
    let canonicalTempPath = StorageAccessPlugin.canonicalUrl(for: tempDir).path
    let storage = StorageAccessPlugin()
    let capsExp = expectation(description: "storage_caps")
    storage.handle(FlutterMethodCall(methodName: "capabilities", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["canPickFolder"] as? Bool, true)
      capsExp.fulfill()
    }
    let grantExp = expectation(description: "storage_grant")
    storage.grantAndPersist(tempDir) { raw in
      let map = raw as? [String: Any]
      XCTAssertEqual(map?["access"] as? String, "native_fs", "grant failed: \(String(describing: raw))")
      XCTAssertEqual(map?["pathOrUri"] as? String, canonicalTempPath)
      grantExp.fulfill()
    }
    wait(for: [capsExp, grantExp], timeout: 5.0)

    let restarted = StorageAccessPlugin()
    restarted.restorePersistedBookmarks()
    let listExp = expectation(description: "storage_persisted")
    restarted.handle(FlutterMethodCall(methodName: "persistedTreeUris", arguments: nil)) { raw in
      let entries = raw as? [[String: Any]] ?? []
      XCTAssertTrue(
        entries.contains { ($0["pathOrUri"] as? String) == canonicalTempPath },
        "persisted entries missing \(canonicalTempPath): \(entries)"
      )
      listExp.fulfill()
    }
    let releaseExp = expectation(description: "storage_release")
    restarted.handle(
      FlutterMethodCall(methodName: "releaseTree", arguments: ["uri": canonicalTempPath])
    ) { raw in
      XCTAssertNil(raw, "releaseTree failed: \(String(describing: raw))")
      releaseExp.fulfill()
    }
    wait(for: [listExp, releaseExp], timeout: 5.0)

    // 3. Probe os_local_model_stream (runs real LanguageModelSession when available, or typed runtime_unavailable).
    var isAvailable = false
    let availExp = expectation(description: "os_model_avail")
    plugin.handle(FlutterMethodCall(methodName: "os_local_model_availability", arguments: nil)) { raw in
      let map = raw as? [String: Any]
      isAvailable = (map?["status"] as? String) == "available"
      availExp.fulfill()
    }
    wait(for: [availExp], timeout: 5.0)

    let streamExp = expectation(description: "os_local_model_stream")
    plugin.handle(
      FlutterMethodCall(
        methodName: "os_local_model_stream",
        arguments: [
          "prompt_id": "l204c_probe",
          "request_id": "l204c_req",
          "user_prompt": "Reply with the single word OK.",
        ]
      )
    ) { raw in
      if isAvailable {
        let map = raw as? [String: Any]
        XCTAssertEqual(map?["runtime_kind"] as? String, "macos_foundation_models", "stream reply: \(String(describing: raw))")
        XCTAssertFalse((map?["completion_text"] as? String ?? "").isEmpty)
        XCTAssertGreaterThanOrEqual(map?["streamed_chunks"] as? Int ?? 0, 1)
      } else {
        let err = raw as? FlutterError
        XCTAssertEqual(err?.code, "runtime_unavailable", "expected runtime_unavailable, got: \(String(describing: raw))")
      }
      streamExp.fulfill()
    }
    wait(for: [streamExp], timeout: 30.0)
  }
}
