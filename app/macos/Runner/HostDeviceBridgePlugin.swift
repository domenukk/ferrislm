import Cocoa
import Contacts
import CoreLocation
import Darwin
import EventKit
import FlutterMacOS
#if canImport(FoundationModels)
import FoundationModels
#endif
import IOKit.ps
import Network
import UserNotifications
import Vision

/// Native macOS MethodChannel plugin for `com.ferrislm.app/host_device_bridge`.
///
/// Implements macOS EventKit (`calendar_query`, `calendar_create`), Contacts (`contacts_search`),
/// Vision OCR (`VNRecognizeTextRequest`), Apple Shortcuts (`/usr/bin/shortcuts run`),
/// `NSWorkspace.shared.open` app intents, `UNUserNotificationCenter` notifications, and hardware telemetry.
public final class HostDeviceBridgePlugin: NSObject, FlutterPlugin {
  static let canonicalChannelName = "com.ferrislm.app/host_device_bridge"
  static let legacyChannelName = "com.ferrislm.host_device_bridge"
  private static let foundationModelsDefaultContextTokens = 4096

  private var canonicalChannel: FlutterMethodChannel?
  private let eventStore = EKEventStore()
  private let contactStore = CNContactStore()
  private let locationManager = CLLocationManager()
  private let pathMonitor = NWPathMonitor()
  private let pathMonitorQueue = DispatchQueue(label: "com.ferrislm.app.macos_network_monitor")
  private let networkLock = NSLock()
  private var currentNetworkType: String = "unknown"
  private var currentNetworkMetered: Bool = false

  override init() {
    super.init()
    pathMonitor.pathUpdateHandler = { [weak self] path in
      guard let self = self else { return }
      let netType = Self.resolveNetworkType(from: path)
      let metered = path.isExpensive || path.isConstrained
      self.networkLock.lock()
      self.currentNetworkType = netType
      self.currentNetworkMetered = metered
      self.networkLock.unlock()
    }
    pathMonitor.start(queue: pathMonitorQueue)
  }

  private func snapshotNetworkState() -> (type: String, metered: Bool) {
    networkLock.lock()
    defer { networkLock.unlock() }
    return (currentNetworkType, currentNetworkMetered)
  }

  deinit {
    pathMonitor.cancel()
  }

  private static func resolveNetworkType(from path: NWPath) -> String {
    guard path.status == .satisfied else {
      return "none"
    }
    if path.usesInterfaceType(.wifi) {
      return "wifi"
    }
    if path.usesInterfaceType(.cellular) {
      return "cellular"
    }
    if path.usesInterfaceType(.wiredEthernet) {
      return "ethernet"
    }
    if path.usesInterfaceType(.loopback) {
      return "loopback"
    }
    return "unknown"
  }

  public static func register(with registrar: FlutterPluginRegistrar) {
    let instance = HostDeviceBridgePlugin()
    let messenger = registrar.messenger
    let channel1 = FlutterMethodChannel(name: canonicalChannelName, binaryMessenger: messenger)
    instance.canonicalChannel = channel1
    registrar.addMethodCallDelegate(instance, channel: channel1)
    let channel2 = FlutterMethodChannel(name: legacyChannelName, binaryMessenger: messenger)
    registrar.addMethodCallDelegate(instance, channel: channel2)
  }

  public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    HeadlessWebViewBridge.register()
    let args = call.arguments as? [String: Any] ?? [:]
    switch call.method {
    case "device_status", "device_get_status":
      handleDeviceStatus(result: result)
    case "device_info", "device_get_info":
      handleDeviceInfo(result: result)
    case "calendar_query", "calendar_list_events":
      handleCalendarQuery(method: call.method, args: args, result: result)
    case "calendar_create", "calendar_create_event":
      handleCalendarCreate(args: args, result: result)
    case "contacts_search":
      handleContactsSearch(args: args, result: result)
    case "device_location", "device_get_location":
      handleDeviceLocation(method: call.method, args: args, result: result)
    case "media_ocr":
      handleMediaOcr(args: args, result: result)
    case "health_summary":
      result(
        FlutterError(
          code: "HEALTH_UNAVAILABLE",
          message: "HealthKit telemetry is not available on macOS",
          details: nil
        )
      )
    case "app_open_intent":
      handleAppOpenIntent(args: args, result: result)
    case "ios_shortcut":
      handleMacShortcut(args: args, result: result)
    case "device_schedule_notification":
      handleScheduleNotification(args: args, result: result)
    case "os_local_model_availability":
      handleOsLocalModelAvailability(result: result)
    case "os_local_model_generate", "os_local_model_stream":
      handleOsLocalModelGenerate(args: args, result: result)
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  private static func queryMacHardwareModel() -> String {
    var size: Int = 0
    guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 1 else {
      return "Mac"
    }
    var buf = [CChar](repeating: 0, count: size)
    guard sysctlbyname("hw.model", &buf, &size, nil, 0) == 0 else {
      return "Mac"
    }
    let model = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
    return model.isEmpty ? "Mac" : model
  }

  private func handleDeviceInfo(result: @escaping FlutterResult) {
    let screen = NSScreen.main
    let widthPts = Double(screen?.frame.width ?? 1440)
    let heightPts = Double(screen?.frame.height ?? 900)
    let scale = Double(screen?.backingScaleFactor ?? 2.0)
    let displayWidthPx = Int((widthPts * scale).rounded())
    let displayHeightPx = Int((heightPts * scale).rounded())
    let displayDpi = scale * 110.0
    let osVer = ProcessInfo.processInfo.operatingSystemVersionString
    let model = Self.queryMacHardwareModel()
    #if arch(x86_64)
    let cpuArch = "x86_64"
    #else
    let cpuArch = "arm64"
    #endif
    let logicalCores = ProcessInfo.processInfo.processorCount
    let physicalCores = ProcessInfo.processInfo.activeProcessorCount
    let appVersion = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "1.0.0"
    let appBuild = (Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? "1"
    result([
      "os_family": "macos",
      "os_name": "macos",
      "os_version": osVer,
      "system_version": "macOS \(osVer)",
      "device_model": model,
      "manufacturer": "Apple",
      "cpu_arch": cpuArch,
      "cpu_cores": logicalCores,
      "logical_cores": logicalCores,
      "physical_cores": physicalCores,
      "total_ram_bytes": Int64(ProcessInfo.processInfo.physicalMemory),
      "display_width_px": displayWidthPx,
      "display_height_px": displayHeightPx,
      "display_dpi": displayDpi,
      "screen_width_px": displayWidthPx,
      "screen_height_px": displayHeightPx,
      "density_dpi": Int(displayDpi.rounded()),
      "locale": Locale.current.identifier,
      "timezone": TimeZone.current.identifier,
      "app_version": appVersion,
      "app_build": appBuild,
      "app_build_number": appBuild,
      "gpu_npu_adapter": "metal",
      "gpu_backend": "metal",
    ])
  }

  private func queryMacBatteryStatus() -> (percent: Int, isCharging: Bool)? {
    guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
          let sources = IOPSCopyPowerSourcesList(snapshot)?.takeRetainedValue() as? [CFTypeRef],
          !sources.isEmpty else {
      return nil
    }
    for source in sources {
      if let desc = IOPSGetPowerSourceDescription(snapshot, source)?.takeUnretainedValue() as? [String: Any],
         let current = desc[kIOPSCurrentCapacityKey as String] as? Int,
         let maxCap = desc[kIOPSMaxCapacityKey as String] as? Int,
         maxCap > 0 {
        let pct = min(100, max(0, (current * 100) / maxCap))
        let charging = (desc[kIOPSIsChargingKey as String] as? Bool)
          ?? ((desc[kIOPSPowerSourceStateKey as String] as? String) == (kIOPSACPowerValue as String))
        return (pct, charging)
      }
    }
    return nil
  }

  private static func queryAvailableRamBytes() -> Int64 {
    var stats = vm_statistics64()
    var count = mach_msg_type_number_t(
      MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size
    )
    let kr = withUnsafeMutablePointer(to: &stats) { statsPtr in
      statsPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
        host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &count)
      }
    }
    guard kr == KERN_SUCCESS else {
      return Int64(ProcessInfo.processInfo.physicalMemory)
    }
    let availablePages = UInt64(stats.free_count) + UInt64(stats.inactive_count)
    let pageSize = UInt64(vm_kernel_page_size)
    return Int64(bitPattern: availablePages &* pageSize)
  }

  private func handleDeviceStatus(result: @escaping FlutterResult) {
    let thermalStr: String
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: thermalStr = "nominal"
    case .fair: thermalStr = "fair"
    case .serious: thermalStr = "serious"
    case .critical: thermalStr = "critical"
    @unknown default: thermalStr = "nominal"
    }
    let battery = queryMacBatteryStatus()
    let batteryPercent = battery?.percent ?? -1
    let isCharging = battery?.isCharging ?? false
    let isLowPower: Bool
    if #available(macOS 12.0, *) {
      isLowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
    } else {
      isLowPower = false
    }
    let freeBytes: Int64
    do {
      let attrs = try FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory())
      guard let resolvedFree = (attrs[.systemFreeSize] as? NSNumber)?.int64Value else {
        result(
          FlutterError(
            code: "UNAVAILABLE",
            message: "Filesystem free space telemetry is unavailable on this host",
            details: nil
          )
        )
        return
      }
      freeBytes = resolvedFree
    } catch {
      result(
        FlutterError(
          code: "UNAVAILABLE",
          message: "Filesystem free space telemetry failed: \(error.localizedDescription)",
          details: nil
        )
      )
      return
    }
    let net = snapshotNetworkState()
    result([
      "battery_level_percent": batteryPercent,
      "battery_percent": batteryPercent,
      "is_charging": isCharging,
      "is_low_power_mode": isLowPower,
      "network_type": net.type,
      "is_metered_connection": net.metered,
      "free_storage_bytes": freeBytes,
      "thermal_state": thermalStr,
      "available_ram_bytes": Self.queryAvailableRamBytes(),
    ])
  }

  private static var isCalendarAuthorized: Bool {
    let status = EKEventStore.authorizationStatus(for: .event)
    if #available(macOS 14.0, *) {
      return status == .fullAccess || status == .authorized
    }
    return status == .authorized
  }

  private static var isContactsAuthorized: Bool {
    CNContactStore.authorizationStatus(for: .contacts) == .authorized
  }

  private var isLocationAuthorized: Bool {
    locationManager.authorizationStatus == .authorizedAlways ||
      locationManager.authorizationStatus == .authorized
  }

  private static func parseIso8601Date(_ raw: String) -> Date? {
    let fractional = ISO8601DateFormatter()
    fractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    if let parsed = fractional.date(from: raw) {
      return parsed
    }
    let plain = ISO8601DateFormatter()
    plain.formatOptions = [.withInternetDateTime]
    return plain.date(from: raw)
  }

  private func handleCalendarQuery(method: String, args: [String: Any], result: @escaping FlutterResult) {
    let requestPermission = (args["request_permission"] as? Bool) ?? (method == "calendar_query")
    if !Self.isCalendarAuthorized && !requestPermission {
      result([[String: Any]]())
      return
    }
    let startIso = (args["start_iso"] as? String) ?? (args["start_time_iso"] as? String) ?? ""
    let endIso = (args["end_iso"] as? String) ?? (args["end_time_iso"] as? String) ?? ""
    let query = (args["query"] as? String) ?? (args["search_query"] as? String)
    let formatter = ISO8601DateFormatter()
    guard let startDate = Self.parseIso8601Date(startIso),
          let endDate = Self.parseIso8601Date(endIso) else {
      result([[String: Any]]())
      return
    }
    let predicate = eventStore.predicateForEvents(withStart: startDate, end: endDate, calendars: nil)
    let events = eventStore.events(matching: predicate)
    let mapped: [[String: Any]] = events.compactMap { event in
      if let query = query, !query.isEmpty {
        if !(event.title?.localizedCaseInsensitiveContains(query) ?? false) {
          return nil
        }
      }
      return [
        "id": event.eventIdentifier ?? UUID().uuidString,
        "event_id": event.eventIdentifier ?? UUID().uuidString,
        "title": event.title ?? "Untitled",
        "location": event.location ?? "",
        "start_iso": formatter.string(from: event.startDate),
        "start_time_iso": formatter.string(from: event.startDate),
        "end_iso": formatter.string(from: event.endDate),
        "end_time_iso": formatter.string(from: event.endDate),
        "attendees": (event.attendees ?? []).compactMap { $0.name },
      ]
    }
    result(mapped)
  }

  private func handleCalendarCreate(args: [String: Any], result: @escaping FlutterResult) {
    guard let title = args["title"] as? String else {
      result(FlutterError(code: "invalid_argument", message: "title required", details: nil))
      return
    }
    let formatter = ISO8601DateFormatter()
    let startIso = (args["start_iso"] as? String) ?? (args["start_time_iso"] as? String) ?? ""
    let endIso = (args["end_iso"] as? String) ?? (args["end_time_iso"] as? String) ?? ""
    let startDate = Self.parseIso8601Date(startIso) ?? Date()
    let endDate = Self.parseIso8601Date(endIso) ?? startDate.addingTimeInterval(3600)
    guard let defaultCalendar = eventStore.defaultCalendarForNewEvents else {
      result(
        FlutterError(
          code: "CALENDAR_UNAVAILABLE",
          message: "No writable default calendar available (check Calendar permission)",
          details: nil
        )
      )
      return
    }
    let event = EKEvent(eventStore: eventStore)
    event.title = title
    event.startDate = startDate
    event.endDate = endDate
    event.location = args["location"] as? String
    event.calendar = defaultCalendar
    do {
      try eventStore.save(event, span: .thisEvent, commit: true)
    } catch {
      result(
        FlutterError(
          code: "CALENDAR_SAVE_FAILED",
          message: error.localizedDescription,
          details: nil
        )
      )
      return
    }
    guard let eventId = event.eventIdentifier, !eventId.isEmpty else {
      result(
        FlutterError(
          code: "CALENDAR_SAVE_FAILED",
          message: "EventKit save completed without assigning an eventIdentifier",
          details: nil
        )
      )
      return
    }
    result([
      "id": eventId,
      "event_id": eventId,
      "title": title,
      "location": event.location ?? "",
      "start_iso": formatter.string(from: startDate),
      "start_time_iso": formatter.string(from: startDate),
      "end_iso": formatter.string(from: endDate),
      "end_time_iso": formatter.string(from: endDate),
      "attendees": (args["attendees"] as? [String]) ?? [],
    ])
  }

  private func handleContactsSearch(args: [String: Any], result: @escaping FlutterResult) {
    let requestPermission = (args["request_permission"] as? Bool) ?? false
    if !Self.isContactsAuthorized && !requestPermission {
      result([[String: Any]]())
      return
    }
    let query = (args["query"] as? String) ?? ""
    let keysToFetch: [CNKeyDescriptor] = [
      CNContactFormatter.descriptorForRequiredKeys(for: .fullName),
      CNContactEmailAddressesKey as CNKeyDescriptor,
      CNContactPhoneNumbersKey as CNKeyDescriptor,
      CNContactOrganizationNameKey as CNKeyDescriptor,
    ]
    let predicate = query.isEmpty
      ? CNContact.predicateForContactsInContainer(withIdentifier: contactStore.defaultContainerIdentifier())
      : CNContact.predicateForContacts(matchingName: query)
    var matched: [[String: Any]] = []
    do {
      let contacts = try contactStore.unifiedContacts(matching: predicate, keysToFetch: keysToFetch)
      for c in contacts {
        matched.append([
          "contact_id": c.identifier,
          "display_name": CNContactFormatter.string(from: c, style: .fullName) ?? "Unknown",
          "emails": c.emailAddresses.map { $0.value as String },
          "phone_numbers": c.phoneNumbers.map { $0.value.stringValue },
          "phones": c.phoneNumbers.map { $0.value.stringValue },
          "organization": c.organizationName,
        ])
      }
      result(matched)
    } catch {
      result(
        FlutterError(
          code: "CONTACTS_UNAVAILABLE",
          message: error.localizedDescription,
          details: nil
        )
      )
    }
  }

  private func handleDeviceLocation(method: String, args: [String: Any], result: @escaping FlutterResult) {
    let requestPermission = (args["request_permission"] as? Bool) ?? (method == "device_location")
    if !isLocationAuthorized && !requestPermission {
      result(
        FlutterError(
          code: "LOCATION_UNAVAILABLE",
          message: "Location permission not yet granted",
          details: nil
        )
      )
      return
    }
    guard let loc = locationManager.location else {
      result(
        FlutterError(
          code: "LOCATION_UNAVAILABLE",
          message: "No location fix available from OS LocationManager",
          details: nil
        )
      )
      return
    }
    result([
      "latitude": loc.coordinate.latitude,
      "latitude_deg": loc.coordinate.latitude,
      "longitude": loc.coordinate.longitude,
      "longitude_deg": loc.coordinate.longitude,
      "accuracy_meters": loc.horizontalAccuracy > 0 ? loc.horizontalAccuracy : 0.0,
      "accuracy_m": loc.horizontalAccuracy > 0 ? loc.horizontalAccuracy : 0.0,
      "altitude_m": loc.altitude,
      "locality": "",
      "city": "",
      "country": "",
      "timezone": TimeZone.current.identifier,
      "motion_state": "stationary",
      "headphones_connected": false,
    ])
  }

  private func handleMediaOcr(args: [String: Any], result: @escaping FlutterResult) {
    let pathOrUri = (args["path_or_uri"] as? String) ?? (args["image_source"] as? String) ?? ""
    guard !pathOrUri.isEmpty,
          let nsImage = NSImage(contentsOfFile: pathOrUri),
          let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
      result(
        FlutterError(
          code: "OCR_UNAVAILABLE",
          message: "Unable to load image file for Vision VNRecognizeTextRequest",
          details: pathOrUri
        )
      )
      return
    }
    let startTime = CFAbsoluteTimeGetCurrent()
    let request = VNRecognizeTextRequest { req, err in
      if let err = err {
        DispatchQueue.main.async {
          result(
            FlutterError(
              code: "OCR_FAILED",
              message: err.localizedDescription,
              details: pathOrUri
            )
          )
        }
        return
      }
      var extracted = ""
      var blocks: [[String: Any]] = []
      if let observations = req.results as? [VNRecognizedTextObservation] {
        for obs in observations {
          if let top = obs.topCandidates(1).first {
            extracted += top.string + "\n"
            blocks.append([
              "text": top.string,
              "confidence": Double(top.confidence),
              "bounding_box": [
                "x": Double(obs.boundingBox.origin.x),
                "y": Double(obs.boundingBox.origin.y),
                "width": Double(obs.boundingBox.size.width),
                "height": Double(obs.boundingBox.size.height),
              ],
            ])
          }
        }
      }
      let elapsedMs = Int((CFAbsoluteTimeGetCurrent() - startTime) * 1000.0)
      DispatchQueue.main.async {
        result([
          "text": extracted.trimmingCharacters(in: .whitespacesAndNewlines),
          "engine_name": "VNRecognizeTextRequest",
          "latency_ms": max(1, elapsedMs),
          "blocks": blocks,
        ])
      }
    }
    request.recognitionLevel = .accurate
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    DispatchQueue.global(qos: .userInitiated).async {
      do {
        try handler.perform([request])
      } catch {
        DispatchQueue.main.async {
          result(
            FlutterError(
              code: "OCR_FAILED",
              message: error.localizedDescription,
              details: pathOrUri
            )
          )
        }
      }
    }
  }

  private func handleAppOpenIntent(args: [String: Any], result: @escaping FlutterResult) {
    guard let uriStr = args["uri"] as? String, let url = URL(string: uriStr) else {
      result(false)
      return
    }
    result(NSWorkspace.shared.open(url))
  }

  private func handleMacShortcut(args: [String: Any], result: @escaping FlutterResult) {
    guard let name = args["name"] as? String, !name.isEmpty else {
      result(FlutterError(code: "invalid_argument", message: "Shortcut name required", details: nil))
      return
    }
    let passedIntentId = (args["intent_id"] as? String) ?? ""
    DispatchQueue.global(qos: .userInitiated).async {
      let proc = Process()
      let outPipe = Pipe()
      let errPipe = Pipe()
      proc.executableURL = URL(fileURLWithPath: "/usr/bin/shortcuts")
      proc.arguments = ["run", name]
      proc.standardOutput = outPipe
      proc.standardError = errPipe
      do {
        try proc.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        let outText = String(data: outData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let exitStatus = proc.terminationStatus
        if exitStatus == 0 {
          let extras: [String: Any] = outText.isEmpty ? [:] : ["output": outText]
          DispatchQueue.main.async {
            var payload: [String: Any] = [
              "status": passedIntentId.isEmpty ? "dispatched" : "completed",
              "resolved_handler": "/usr/bin/shortcuts:\(name)",
              "result_code": 0,
              "extras": extras,
              "tainted": false,
            ]
            if !passedIntentId.isEmpty {
              payload["intent_id"] = passedIntentId
            }
            result(payload)
          }
        } else {
          let errText = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
          DispatchQueue.main.async {
            result(
              FlutterError(
                code: "SHORTCUT_FAILED",
                message: errText.isEmpty ? "shortcuts exited with status \(exitStatus)" : errText,
                details: name
              )
            )
          }
        }
      } catch {
        DispatchQueue.main.async {
          result(
            FlutterError(
              code: "SHORTCUT_FAILED",
              message: error.localizedDescription,
              details: name
            )
          )
        }
      }
    }
  }

  private func handleScheduleNotification(args: [String: Any], result: @escaping FlutterResult) {
    let content = UNMutableNotificationContent()
    content.title = (args["title"] as? String) ?? "ferrisLM Notification"
    content.body = (args["body"] as? String) ?? ""
    let req = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
    UNUserNotificationCenter.current().add(req) { _ in
      DispatchQueue.main.async { result(true) }
    }
  }

  private static func mapFoundationModelsReason(_ rawDesc: String) -> String {
    let lower = rawDesc.lowercased()
    if lower.contains("noteligible") {
      return "hardware_not_eligible"
    }
    if lower.contains("notenabled") || lower.contains("disabled") {
      return "system_setting_disabled"
    }
    if lower.contains("notready") || lower.contains("download") {
      return "model_assets_not_downloaded"
    }
    return "hardware_not_eligible"
  }

  private func handleOsLocalModelAvailability(result: @escaping FlutterResult) {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
      let systemModel = SystemLanguageModel.default
      switch systemModel.availability {
      case .available:
        result([
          "status": "available",
          "runtime_kind": "macos_foundation_models",
          "model_id": "apple.foundation-models.system-default",
          "max_context_tokens": Self.foundationModelsDefaultContextTokens,
          "supports_guided_json": true,
        ])
      case .unavailable(let reason):
        result([
          "status": "unavailable",
          "runtime_kind": "macos_foundation_models",
          "reason": Self.mapFoundationModelsReason(String(describing: reason)),
          "detail": "SystemLanguageModel.default is unavailable: \(reason)",
        ])
      @unknown default:
        result([
          "status": "unavailable",
          "runtime_kind": "macos_foundation_models",
          "reason": "hardware_not_eligible",
          "detail": "Unknown SystemLanguageModel availability state",
        ])
      }
      return
    }
    #endif
    result([
      "status": "unavailable",
      "runtime_kind": "macos_foundation_models",
      "reason": "unsupported_os_version",
      "detail": "Requires macOS 26.0+ with FoundationModels.framework",
    ])
  }

  private func handleOsLocalModelGenerate(args: [String: Any], result: @escaping FlutterResult) {
    let promptId = (args["prompt_id"] as? String) ?? "prompt_0"
    let requestId = (args["request_id"] as? String) ?? promptId
    guard let userPrompt = args["user_prompt"] as? String, !userPrompt.isEmpty else {
      result(FlutterError(code: "invalid_args", message: "user_prompt is required", details: nil))
      return
    }
    let systemInstructions = args["system_instructions"] as? String
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
      let systemModel = SystemLanguageModel.default
      guard case .available = systemModel.availability else {
        result(
          FlutterError(
            code: "runtime_unavailable",
            message: "SystemLanguageModel.default is not available on this Mac",
            details: promptId
          )
        )
        return
      }
      Task { @MainActor [weak self] in
        do {
          let session: LanguageModelSession = (systemInstructions?.isEmpty == false)
            ? LanguageModelSession(instructions: systemInstructions!)
            : LanguageModelSession()
          var accumulated = ""
          var chunkCount = 0
          for try await snapshot in session.streamResponse(to: userPrompt) {
            let currentText = snapshot.content
            if currentText.count > accumulated.count {
              let delta = String(currentText.dropFirst(accumulated.count))
              accumulated = currentText
              chunkCount += 1
              self?.canonicalChannel?.invokeMethod(
                "onOsModelStreamDelta",
                arguments: [
                  "event": "delta",
                  "request_id": requestId,
                  "prompt_id": promptId,
                  "delta": delta,
                  "accumulated": accumulated,
                  "runtime_kind": "macos_foundation_models",
                  "model_id": "apple.foundation-models.system-default",
                ]
              )
            }
          }
          if accumulated.isEmpty {
            accumulated = try await session.respond(to: userPrompt).content
          }
          self?.canonicalChannel?.invokeMethod(
            "onOsModelStreamComplete",
            arguments: [
              "event": "complete",
              "request_id": requestId,
              "prompt_id": promptId,
              "final_text": accumulated,
              "runtime_kind": "macos_foundation_models",
              "model_id": "apple.foundation-models.system-default",
            ]
          )
          result([
            "request_id": requestId,
            "prompt_id": promptId,
            "completion_text": accumulated,
            "runtime_kind": "macos_foundation_models",
            "model_id": "apple.foundation-models.system-default",
            "streamed_chunks": chunkCount,
          ])
        } catch {
          self?.canonicalChannel?.invokeMethod(
            "onOsModelStreamError",
            arguments: [
              "event": "error",
              "request_id": requestId,
              "prompt_id": promptId,
              "message": error.localizedDescription,
            ]
          )
          result(
            FlutterError(
              code: "generation_failed",
              message: error.localizedDescription,
              details: promptId
            )
          )
        }
      }
      return
    }
    #endif
    result(
      FlutterError(
        code: "unsupported_os_version",
        message: "Requires macOS 26.0+ with FoundationModels.framework",
        details: promptId
      )
    )
  }
}
