import AVFoundation
import Contacts
import CoreLocation
import CoreMotion
import Darwin
import EventKit
import Flutter
import Network
import os
import UIKit

/// Device telemetry, EventKit calendar, Contacts, CoreLocation, and CoreMotion handlers
/// for [`HostDeviceBridgePlugin`] (`L181.D`).
extension HostDeviceBridgePlugin {
  // MARK: - Device Telemetry & Info

  func handleDeviceInfo(result: @escaping FlutterResult) {
    let windowScenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
    let activeScene = windowScenes.first { $0.activationState == .foregroundActive } ?? windowScenes.first
    let bounds: CGRect
    let scale: CGFloat
    if let scene = activeScene {
      bounds = scene.coordinateSpace.bounds
      scale = scene.screen.scale
    } else {
      bounds = UIScreen.main.bounds
      scale = UIScreen.main.scale
    }
    let widthPx = Int((bounds.width * scale).rounded())
    let heightPx = Int((bounds.height * scale).rounded())
    let densityDpi = Double(scale) * 160.0
    let osVer = UIDevice.current.systemVersion
    let logicalCores = ProcessInfo.processInfo.processorCount
    let physicalCores = ProcessInfo.processInfo.activeProcessorCount
    let appVersion = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "1.0.0"
    let appBuild = (Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? "1"
    result([
      "os_family": "ios",
      "os_name": "ios",
      "os_version": osVer,
      "system_version": "iOS \(osVer)",
      "ios_system_version": osVer,
      "device_model": UIDevice.current.model,
      "manufacturer": "Apple",
      "cpu_arch": "arm64",
      "cpu_cores": logicalCores,
      "logical_cores": logicalCores,
      "physical_cores": physicalCores,
      "total_ram_bytes": Int64(ProcessInfo.processInfo.physicalMemory),
      "display_width_px": widthPx,
      "display_height_px": heightPx,
      "display_dpi": densityDpi,
      "screen_width_px": widthPx,
      "screen_height_px": heightPx,
      "density_dpi": Int(densityDpi.rounded()),
      "locale": Locale.current.identifier,
      "timezone": TimeZone.current.identifier,
      "app_version": appVersion,
      "app_build": appBuild,
      "app_build_number": appBuild,
      "gpu_npu_adapter": "metal",
      "gpu_backend": "metal",
      "has_hinge": FoldablePosturePlugin.shared.hasHinge,
      "fold_posture": FoldablePosturePlugin.shared.currentStatusName,
    ])
  }

  func handleDeviceStatus(result: @escaping FlutterResult) {
    UIDevice.current.isBatteryMonitoringEnabled = true
    let rawBattery = UIDevice.current.batteryLevel
    let hasBattery = rawBattery >= 0 && UIDevice.current.batteryState != .unknown
    let batteryPercent = hasBattery ? Int(rawBattery * 100.0) : -1
    let isCharging = hasBattery && (UIDevice.current.batteryState == .charging || UIDevice.current.batteryState == .full)
    let isLowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
    let thermalStatus = ClusterWorkerKeepAwakeBridge.mapThermalState(
      ProcessInfo.processInfo.thermalState
    )
    let linkInfo = ClusterWorkerKeepAwakeBridge.shared.currentLinkSnapshot()
    let freeBytes: Int64
    do {
      let attrs = try FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory())
      guard let resolvedFree = (attrs[.systemFreeSize] as? NSNumber)?.int64Value else {
        result(FlutterError(code: "UNAVAILABLE", message: "Filesystem free space telemetry is unavailable on this host", details: nil))
        return
      }
      freeBytes = resolvedFree
    } catch {
      result(FlutterError(code: "UNAVAILABLE", message: error.localizedDescription, details: nil))
      return
    }
    let ramBytes = Int64(os_proc_available_memory())
    let net = snapshotNetworkState()
    result([
      "battery_level_percent": batteryPercent,
      "battery_percent": batteryPercent,
      "is_charging": isCharging,
      "is_low_power_mode": isLowPower,
      "network_type": net.type,
      "transport_kind": linkInfo.transportKind,
      "wifi_frequency_mhz": 0,
      "is_metered_connection": net.metered,
      "free_storage_bytes": freeBytes,
      "thermal_state": thermalStatus.label,
      "thermal_status_level": thermalStatus.level,
      "available_ram_bytes": ramBytes,
    ])
  }

  // MARK: - Calendar

  static var isCalendarAuthorized: Bool {
    let status = EKEventStore.authorizationStatus(for: .event)
    if #available(iOS 17.0, *) {
      return status == .fullAccess || status == .authorized
    }
    return status == .authorized
  }

  static var isContactsAuthorized: Bool {
    let status = CNContactStore.authorizationStatus(for: .contacts)
    if #available(iOS 18.0, *) {
      return status == .authorized || status == .limited
    }
    return status == .authorized
  }

  var isLocationAuthorized: Bool {
    let status = locationManager.authorizationStatus
    return status == .authorizedWhenInUse || status == .authorizedAlways
  }

  static func parseIso8601Date(_ raw: String) -> Date? {
    let fractional = ISO8601DateFormatter()
    fractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    if let parsed = fractional.date(from: raw) {
      return parsed
    }
    let plain = ISO8601DateFormatter()
    plain.formatOptions = [.withInternetDateTime]
    return plain.date(from: raw)
  }

  func handleCalendarQuery(method: String, args: [String: Any], result: @escaping FlutterResult) {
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
      let attendees = (event.attendees ?? []).compactMap { $0.name ?? $0.url.absoluteString }
      return [
        "id": event.eventIdentifier ?? UUID().uuidString,
        "event_id": event.eventIdentifier ?? UUID().uuidString,
        "title": event.title ?? "Untitled",
        "location": event.location ?? "",
        "start_iso": formatter.string(from: event.startDate),
        "start_time_iso": formatter.string(from: event.startDate),
        "end_iso": formatter.string(from: event.endDate),
        "end_time_iso": formatter.string(from: event.endDate),
        "attendees": attendees,
      ]
    }
    result(mapped)
  }

  func handleCalendarCreate(args: [String: Any], result: @escaping FlutterResult) {
    guard let title = args["title"] as? String else {
      result(FlutterError(code: "invalid_argument", message: "title required", details: nil))
      return
    }
    let startIso = (args["start_iso"] as? String) ?? (args["start_time_iso"] as? String) ?? ""
    let endIso = (args["end_iso"] as? String) ?? (args["end_time_iso"] as? String) ?? ""
    let location = args["location"] as? String
    let notes = args["notes"] as? String
    let attendees = (args["attendees"] as? [String]) ?? []

    let formatter = ISO8601DateFormatter()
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
    event.location = location
    event.notes = notes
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
      "location": location ?? "",
      "start_iso": formatter.string(from: startDate),
      "start_time_iso": formatter.string(from: startDate),
      "end_iso": formatter.string(from: endDate),
      "end_time_iso": formatter.string(from: endDate),
      "attendees": attendees,
    ])
  }

  // MARK: - Contacts

  func handleContactsSearch(args: [String: Any], result: @escaping FlutterResult) {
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
        let name = CNContactFormatter.string(from: c, style: .fullName) ?? "Unknown"
        let emails = c.emailAddresses.map { $0.value as String }
        let phones = c.phoneNumbers.map { $0.value.stringValue }
        matched.append([
          "contact_id": c.identifier,
          "display_name": name,
          "emails": emails,
          "phone_numbers": phones,
          "phones": phones,
          "organization": c.organizationName,
        ])
      }
      result(matched)
    } catch {
      result(FlutterError(code: "CONTACTS_UNAVAILABLE", message: error.localizedDescription, details: nil))
    }
  }

  // MARK: - Location

  func handleDeviceLocation(method: String, args: [String: Any], result: @escaping FlutterResult) {
    let requestPermission = (args["request_permission"] as? Bool) ?? (method == "device_location")
    if !isLocationAuthorized {
      guard requestPermission else {
        result(FlutterError(code: "LOCATION_UNAVAILABLE", message: "Location permission not yet granted", details: nil))
        return
      }
      locationManager.requestWhenInUseAuthorization()
    }
    locationManager.startUpdatingLocation()
    guard let loc = lastKnownLocation ?? locationManager.location else {
      result(FlutterError(code: "LOCATION_UNAVAILABLE", message: "No location fix available from OS LocationManager", details: nil))
      return
    }
    let speedMps = loc.speed >= 0 ? loc.speed : 0.0
    let fallbackMotion: String
    if let cached = latestMotionState {
      fallbackMotion = cached
    } else if speedMps > 6.0 {
      fallbackMotion = "driving"
    } else if speedMps > 1.8 {
      fallbackMotion = "running"
    } else if speedMps > 0.4 {
      fallbackMotion = "walking"
    } else {
      fallbackMotion = "stationary"
    }
    let outputs = AVAudioSession.sharedInstance().currentRoute.outputs
    let headphonesConnected = outputs.contains { port in
      port.portType == .headphones ||
        port.portType == .bluetoothA2DP ||
        port.portType == .bluetoothHFP ||
        port.portType == .bluetoothLE ||
        port.portType == .usbAudio ||
        port.portType == .airPlay
    }
    let buildPayload: (String) -> [String: Any] = { motion in
      [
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
        "motion_state": motion,
        "headphones_connected": headphonesConnected,
      ]
    }
    let motionAuthorized = CMMotionActivityManager.authorizationStatus() == .authorized
    if CMMotionActivityManager.isActivityAvailable() && (motionAuthorized || requestPermission) {
      startMotionUpdatesIfNeeded()
      let now = Date()
      motionActivityManager.queryActivityStarting(
        from: now.addingTimeInterval(-300),
        to: now,
        to: .main
      ) { [weak self] activities, _ in
        let resolved: String
        if let lastAct = activities?.last {
          resolved = Self.classifyMotionActivity(lastAct)
          self?.latestMotionState = resolved
        } else {
          resolved = fallbackMotion
        }
        result(buildPayload(resolved))
      }
    } else {
      result(buildPayload(fallbackMotion))
    }
  }

  // MARK: - Health Summary (CoreMotion CMPedometer under NSMotionUsageDescription)

  func handleHealthSummary(args: [String: Any], result: @escaping FlutterResult) {
    guard CMPedometer.isStepCountingAvailable() else {
      result(
        FlutterError(
          code: Self.errorCodeHealthUnavailable,
          message: "CoreMotion step counting hardware is not available on this device",
          details: nil
        )
      )
      return
    }
    let requestPermission = (args["request_permission"] as? Bool) ?? false
    let authStatus = CMPedometer.authorizationStatus()
    if authStatus == .denied || authStatus == .restricted || (authStatus == .notDetermined && !requestPermission) {
      result(
        FlutterError(
          code: Self.errorCodeHealthUnavailable,
          message: "Motion & Fitness step count permission is not granted",
          details: nil
        )
      )
      return
    }
    let now = Date()
    let startOfDay = Calendar.current.startOfDay(for: now)
    pedometer.queryPedometerData(from: startOfDay, to: now) { data, error in
      DispatchQueue.main.async {
        if let error = error {
          result(
            FlutterError(
              code: Self.errorCodeHealthUnavailable,
              message: error.localizedDescription,
              details: nil
            )
          )
          return
        }
        guard let pedometerData = data else {
          result(
            FlutterError(
              code: Self.errorCodeHealthUnavailable,
              message: "No CoreMotion pedometer step count samples recorded for today",
              details: nil
            )
          )
          return
        }
        let steps = pedometerData.numberOfSteps.intValue
        result([
          Self.keySteps: steps,
          Self.keyTotalSteps: steps,
        ])
      }
    }
  }
}

// MARK: - iOS Cluster Worker Keep-Awake, OLED Dim, & Ethernet-First Telemetry Bridge

/// Manages `com.ferrislm.app/foreground_service` (and cluster server calls on
/// `com.ferrislm.app/service`) on iOS: prevents auto-lock via `isIdleTimerDisabled`,
/// optionally dims OLED brightness to `0.04` (restoring prior brightness on stop/disable/exit),
/// and reports live battery, thermal, and Ethernet-first LAN link telemetry.
final class ClusterWorkerKeepAwakeBridge: NSObject {
  static let shared = ClusterWorkerKeepAwakeBridge()
  static let foregroundChannelName = "com.ferrislm.app/foreground_service"

  private enum Constants {
    static let methodStartServerService = "startServerService"
    static let methodStartServerForeground = "startServerForeground"
    static let methodUpdateServerForeground = "updateServerForeground"
    static let methodUpdateMobilePolicy = "updateMobileServingPolicy"
    static let methodStopServerService = "stopServerService"
    static let methodStopServerForeground = "stopServerForeground"
    static let methodSetScreenPolicy = "setClusterWorkerScreenPolicy"
    static let methodGetTelemetry = "getClusterWorkerTelemetry"

    static let argForegroundServiceLocks = "foregroundServiceLocks"
    static let argKeepScreenOn = "keepScreenOn"
    static let argDimScreen = "dimScreen"

    static let transportEthernet = "ethernet"
    static let transportUsb = "usb"
    static let transportWifi = "wifi"
    static let transportCellular = "cellular"
    static let transportNone = "none"

    static let dimmedScreenBrightness: CGFloat = 0.04
    static let defaultBatteryPercent: Int = 100
    static let priorityEthernet: Int = 0
    static let priorityUsb: Int = 1
    static let priorityWifi: Int = 2
    static let priorityOther: Int = 3
    static let priorityDeprioritized: Int = 4
    static let ipv4BufferSize: Int = Int(NI_MAXHOST)
  }

  struct ThermalMapping {
    let level: Int
    let throttling: Bool
    let label: String
  }

  struct IosLinkSnapshot {
    let transportKind: String
    let preferredLanIp: String
  }

  private struct Ipv4InterfaceCandidate {
    let priority: Int
    let name: String
    let address: String
  }

  private let monitor = NWPathMonitor()
  private let monitorQueue = DispatchQueue(label: "com.ferrislm.app.cluster_link_monitor")
  private let pathLock = NSLock()
  private var latestPath: NWPath?

  private var isServerRunning: Bool = false
  private var isServerForegroundActive: Bool = false
  private var isExplicitKeepScreenOn: Bool = false
  private var isDimRequested: Bool = false
  private var savedScreenBrightness: CGFloat?

  var onPolicyChanged: (() -> Void)?

  var shouldDisableIdleTimer: Bool {
    isServerForegroundActive || isExplicitKeepScreenOn
  }

  private override init() {
    super.init()
    monitor.pathUpdateHandler = { [weak self] path in
      guard let self = self else { return }
      self.pathLock.lock()
      self.latestPath = path
      self.pathLock.unlock()
    }
    monitor.start(queue: monitorQueue)
  }

  deinit {
    monitor.cancel()
  }

  static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(
      name: foregroundChannelName,
      binaryMessenger: registrar.messenger()
    )
    channel.setMethodCallHandler { call, result in
      if !shared.handleIfSupported(call, result: result) {
        result(FlutterMethodNotImplemented)
      }
    }
  }

  static func mapThermalState(_ state: ProcessInfo.ThermalState) -> ThermalMapping {
    switch state {
    case .nominal:
      return ThermalMapping(level: 0, throttling: false, label: "nominal")
    case .fair:
      return ThermalMapping(level: 1, throttling: false, label: "fair")
    case .serious:
      return ThermalMapping(level: 2, throttling: true, label: "serious")
    case .critical:
      return ThermalMapping(level: 3, throttling: true, label: "critical")
    @unknown default:
      return ThermalMapping(level: 0, throttling: false, label: "nominal")
    }
  }

  func handleIfSupported(_ call: FlutterMethodCall, result: @escaping FlutterResult) -> Bool {
    let args = call.arguments as? [String: Any]
    switch call.method {
    case Constants.methodStartServerService, Constants.methodStartServerForeground:
      runOnMain {
        let wantsLocks = (args?[Constants.argForegroundServiceLocks] as? Bool) ?? true
        self.isServerRunning = true
        self.isServerForegroundActive = wantsLocks
        if let explicitKeep = args?[Constants.argKeepScreenOn] as? Bool {
          self.isExplicitKeepScreenOn = explicitKeep
        }
        self.isDimRequested = (args?[Constants.argDimScreen] as? Bool) ?? false
        self.applyIdleTimerAndBrightnessOnMain()
        result(true)
      }
      return true

    case Constants.methodUpdateServerForeground, Constants.methodUpdateMobilePolicy:
      runOnMain {
        if let wantsLocks = args?[Constants.argForegroundServiceLocks] as? Bool {
          self.isServerForegroundActive = self.isServerRunning && wantsLocks
        }
        if let explicitKeep = args?[Constants.argKeepScreenOn] as? Bool {
          self.isExplicitKeepScreenOn = explicitKeep
          if !explicitKeep {
            self.isDimRequested = false
          }
        }
        if let dim = args?[Constants.argDimScreen] as? Bool {
          self.isDimRequested = dim
        }
        self.applyIdleTimerAndBrightnessOnMain()
        result(true)
      }
      return true

    case Constants.methodStopServerService, Constants.methodStopServerForeground:
      runOnMain {
        self.resetClusterKeepAwakeOnMain()
        result(true)
      }
      return true

    case Constants.methodSetScreenPolicy:
      runOnMain {
        let keepOn = (args?[Constants.argKeepScreenOn] as? Bool) ?? false
        let dim = (args?[Constants.argDimScreen] as? Bool) ?? false
        self.isExplicitKeepScreenOn = keepOn
        self.isDimRequested = keepOn && dim
        self.applyIdleTimerAndBrightnessOnMain()
        result(true)
      }
      return true

    case Constants.methodGetTelemetry:
      runOnMain {
        result(self.readTelemetryOnMain())
      }
      return true

    default:
      return false
    }
  }

  func handleApplicationWillTerminate(_ application: UIApplication) {
    runOnMain {
      self.isServerRunning = false
      self.isServerForegroundActive = false
      self.isExplicitKeepScreenOn = false
      self.isDimRequested = false
      self.restoreBrightnessIfNeededOnMain()
      application.isIdleTimerDisabled = false
      self.onPolicyChanged?()
    }
  }

  private func resetClusterKeepAwakeOnMain() {
    isServerRunning = false
    isServerForegroundActive = false
    isExplicitKeepScreenOn = false
    isDimRequested = false
    restoreBrightnessIfNeededOnMain()
    UIApplication.shared.isIdleTimerDisabled = false
    onPolicyChanged?()
  }

  private func applyIdleTimerAndBrightnessOnMain() {
    let keepAlive = shouldDisableIdleTimer
    UIApplication.shared.isIdleTimerDisabled = keepAlive
    onPolicyChanged?()

    let shouldDim = keepAlive && isDimRequested
    if shouldDim {
      let screen = resolveActiveScreenOnMain()
      if savedScreenBrightness == nil {
        savedScreenBrightness = screen.brightness
      }
      screen.brightness = Constants.dimmedScreenBrightness
    } else {
      restoreBrightnessIfNeededOnMain()
    }
  }

  private func restoreBrightnessIfNeededOnMain() {
    guard let prior = savedScreenBrightness else { return }
    savedScreenBrightness = nil
    resolveActiveScreenOnMain().brightness = prior
  }

  private func resolveActiveScreenOnMain() -> UIScreen {
    let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
    if let activeScene = scenes.first(where: { $0.activationState == .foregroundActive })
      ?? scenes.first
    {
      return activeScene.screen
    }
    return UIScreen.main
  }

  private func readTelemetryOnMain() -> [String: Any] {
    let device = UIDevice.current
    device.isBatteryMonitoringEnabled = true
    let rawBattery = device.batteryLevel
    let batteryState = device.batteryState
    let batteryPercent: Int
    if rawBattery >= 0 && batteryState != .unknown {
      batteryPercent = min(100, max(0, Int((rawBattery * 100.0).rounded())))
    } else {
      batteryPercent = Constants.defaultBatteryPercent
    }
    let isCharging = batteryState == .charging || batteryState == .full
    let thermal = Self.mapThermalState(ProcessInfo.processInfo.thermalState)
    let link = currentLinkSnapshot()
    let freeStorage: Int64
    do {
      let attrs = try FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory())
      freeStorage = (attrs[.systemFreeSize] as? NSNumber)?.int64Value ?? 0
    } catch {
      os_log(.debug, "Cluster telemetry free storage probe failed: %{public}@", error.localizedDescription)
      freeStorage = 0
    }
    let idleDisabled = UIApplication.shared.isIdleTimerDisabled
    let dimActive = savedScreenBrightness != nil

    return [
      "battery_percent": batteryPercent,
      "is_charging": isCharging,
      "thermal_status_level": thermal.level,
      "thermal_throttling": thermal.throttling,
      "free_storage_bytes": freeStorage,
      "transport_kind": link.transportKind,
      "wifi_frequency_mhz": 0,
      "link_downstream_mbps": 0,
      "wake_lock_held": idleDisabled,
      "low_latency_wifi_lock_held": false,
      "keep_screen_on": isExplicitKeepScreenOn,
      "dim_screen": dimActive,
      "preferred_lan_ip": link.preferredLanIp,
    ]
  }

  func currentLinkSnapshot() -> IosLinkSnapshot {
    pathLock.lock()
    let path = latestPath ?? monitor.currentPath
    pathLock.unlock()

    var wiredIfaces = Set<String>()
    var wifiIfaces = Set<String>()
    var cellularIfaces = Set<String>()
    for iface in path.availableInterfaces {
      let lower = iface.name.lowercased()
      switch iface.type {
      case .wiredEthernet:
        wiredIfaces.insert(lower)
      case .wifi:
        wifiIfaces.insert(lower)
      case .cellular:
        cellularIfaces.insert(lower)
      default:
        break
      }
    }

    let candidates = enumerateIpv4Candidates(
      wiredIfaces: wiredIfaces,
      wifiIfaces: wifiIfaces,
      cellularIfaces: cellularIfaces
    )
    let hasEthernetCandidate = candidates.contains { $0.priority == Constants.priorityEthernet }
    let hasUsbCandidate = candidates.contains { $0.priority == Constants.priorityUsb }
    let hasWifiCandidate = candidates.contains { $0.priority == Constants.priorityWifi }

    let transportKind: String
    if path.usesInterfaceType(.wiredEthernet) || hasEthernetCandidate {
      transportKind = Constants.transportEthernet
    } else if hasUsbCandidate {
      transportKind = Constants.transportUsb
    } else if path.usesInterfaceType(.wifi) || hasWifiCandidate {
      transportKind = Constants.transportWifi
    } else if path.usesInterfaceType(.cellular) {
      transportKind = Constants.transportCellular
    } else {
      transportKind = Constants.transportNone
    }

    let preferredIp =
      candidates.first(where: { $0.priority < Constants.priorityDeprioritized })?.address ?? ""
    return IosLinkSnapshot(transportKind: transportKind, preferredLanIp: preferredIp)
  }

  private func enumerateIpv4Candidates(
    wiredIfaces: Set<String>,
    wifiIfaces: Set<String>,
    cellularIfaces: Set<String>
  ) -> [Ipv4InterfaceCandidate] {
    var ifaddrPtr: UnsafeMutablePointer<ifaddrs>?
    guard getifaddrs(&ifaddrPtr) == 0, let firstAddr = ifaddrPtr else {
      return []
    }
    defer { freeifaddrs(firstAddr) }

    var candidates: [Ipv4InterfaceCandidate] = []
    var seenIps = Set<String>()
    var cursor: UnsafeMutablePointer<ifaddrs>? = firstAddr
    while let entry = cursor?.pointee {
      defer { cursor = entry.ifa_next }
      let flags = Int32(entry.ifa_flags)
      guard (flags & IFF_UP) != 0, (flags & IFF_LOOPBACK) == 0 else { continue }
      guard let addrPtr = entry.ifa_addr, addrPtr.pointee.sa_family == sa_family_t(AF_INET) else {
        continue
      }
      var hostBuffer = [CChar](repeating: 0, count: Constants.ipv4BufferSize)
      let status = getnameinfo(
        addrPtr,
        socklen_t(addrPtr.pointee.sa_len),
        &hostBuffer,
        socklen_t(hostBuffer.count),
        nil,
        0,
        NI_NUMERICHOST
      )
      guard status == 0 else { continue }
      let ip = String(cString: hostBuffer)
      if ip.hasPrefix("127.") || ip.hasPrefix("169.254.") || !seenIps.insert(ip).inserted {
        continue
      }
      let name = String(cString: entry.ifa_name)
      let lower = name.lowercased()
      let priority = Self.rankIosInterface(
        lower,
        wiredIfaces: wiredIfaces,
        wifiIfaces: wifiIfaces,
        cellularIfaces: cellularIfaces
      )
      candidates.append(Ipv4InterfaceCandidate(priority: priority, name: name, address: ip))
    }

    candidates.sort { lhs, rhs in
      if lhs.priority != rhs.priority {
        return lhs.priority < rhs.priority
      }
      return lhs.name < rhs.name
    }
    return candidates
  }

  private static func rankIosInterface(
    _ lower: String,
    wiredIfaces: Set<String>,
    wifiIfaces: Set<String>,
    cellularIfaces: Set<String>
  ) -> Int {
    if wiredIfaces.contains(lower) || lower.hasPrefix("eth") {
      return Constants.priorityEthernet
    }
    if lower.hasPrefix("bridge") || lower.hasPrefix("usb") {
      return Constants.priorityUsb
    }
    if lower.hasPrefix("en") && lower != "en0" && !wifiIfaces.contains(lower) {
      return Constants.priorityUsb
    }
    if wifiIfaces.contains(lower) || lower.hasPrefix("en") || lower.hasPrefix("wlan") {
      return Constants.priorityWifi
    }
    if cellularIfaces.contains(lower)
      || lower.hasPrefix("pdp_ip")
      || lower.hasPrefix("utun")
      || lower.hasPrefix("ipsec")
    {
      return Constants.priorityDeprioritized
    }
    return Constants.priorityOther
  }

  private func runOnMain(_ block: @escaping () -> Void) {
    if Thread.isMainThread {
      block()
    } else {
      DispatchQueue.main.async(execute: block)
    }
  }
}
