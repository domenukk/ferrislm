#if canImport(ActivityKit)
import ActivityKit

@available(iOS 16.2, *)
struct FerrisTurnAttributes: ActivityAttributes {
  public struct ContentState: Codable, Hashable {
    var title: String
    var subtitle: String
    var progress: Double
    var badgeText: String
  }
  var activityId: String
}
#endif
import AVFoundation
import Contacts
import CoreLocation
import CoreMotion
import EventKit
import Flutter
import Network
import Speech
import UIKit

/// Native iOS MethodChannel plugin for `com.ferrislm.app/host_device_bridge` and `com.ferrislm.app/voice_dictation`.
///
/// Split across cohesive extension files (`HostDeviceBridgePlugin+Telemetry.swift` and
/// `HostDeviceBridgePlugin+Media.swift`) to keep each unit concise (`L181.D`).
final class HostDeviceBridgePlugin: NSObject, FlutterPlugin, CLLocationManagerDelegate {
  static let canonicalChannelName = "com.ferrislm.app/host_device_bridge"
  static let legacyChannelName = "com.ferrislm.host_device_bridge"
  static let voiceDictationChannelName = "com.ferrislm.app/voice_dictation"

  static let maxBufferedEvents = 256
  static let maxSharedUris = 10
  static let maxInboundTextChars = 16384
  static let errorCodeHealthUnavailable = "HEALTH_UNAVAILABLE"
  static let keySteps = "steps"
  static let keyTotalSteps = "total_steps"
  static let foundationModelsDefaultContextTokens = 4096
  static var pendingAiIntents: [[String: Any]] = []
  static var completedIntentResults: [[String: Any]] = []
  static var liveActivities: [String: [String: Any]] = [:]
  static var intentSeq: Int = 0

  var canonicalChannel: FlutterMethodChannel?
  var voiceDictationChannel: FlutterMethodChannel?
  let eventStore = EKEventStore()
  let contactStore = CNContactStore()
  let locationManager = CLLocationManager()
  let motionActivityManager = CMMotionActivityManager()
  let pedometer = CMPedometer()
  let pathMonitor = NWPathMonitor()
  let pathMonitorQueue = DispatchQueue(label: "com.ferrislm.app.network_monitor")
  let networkLock = NSLock()
  var currentNetworkType: String = "unknown"
  var currentNetworkMetered: Bool = false
  var lastKnownLocation: CLLocation?
  var latestMotionState: String?
  var motionUpdatesStarted: Bool = false
  let speechRecognizer = SFSpeechRecognizer(locale: Locale.current)
  let audioEngine = AVAudioEngine()
  var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
  var recognitionTask: SFSpeechRecognitionTask?
  var latestTranscript: String = ""
  var recordedPcmBytes = Data()

  override init() {
    super.init()
    locationManager.delegate = self
    locationManager.desiredAccuracy = kCLLocationAccuracyHundredMeters
    if CMMotionActivityManager.isActivityAvailable(),
       CMMotionActivityManager.authorizationStatus() == .authorized {
      startMotionUpdatesIfNeeded()
    }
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

  func snapshotNetworkState() -> (type: String, metered: Bool) {
    networkLock.lock()
    defer { networkLock.unlock() }
    return (currentNetworkType, currentNetworkMetered)
  }

  func startMotionUpdatesIfNeeded() {
    guard !motionUpdatesStarted, CMMotionActivityManager.isActivityAvailable() else {
      return
    }
    motionUpdatesStarted = true
    motionActivityManager.startActivityUpdates(to: .main) { [weak self] activity in
      guard let self = self, let act = activity else { return }
      self.latestMotionState = Self.classifyMotionActivity(act)
    }
  }

  deinit {
    if motionUpdatesStarted, CMMotionActivityManager.isActivityAvailable() {
      motionActivityManager.stopActivityUpdates()
    }
    pathMonitor.cancel()
  }

  static func classifyMotionActivity(_ act: CMMotionActivity) -> String {
    if act.automotive { return "driving" }
    if act.running { return "running" }
    if act.cycling { return "cycling" }
    if act.walking { return "walking" }
    if act.stationary { return "stationary" }
    return "stationary"
  }

  static func resolveNetworkType(from path: NWPath) -> String {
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
    let messenger = registrar.messenger()
    let channel1 = FlutterMethodChannel(name: canonicalChannelName, binaryMessenger: messenger)
    instance.canonicalChannel = channel1
    registrar.addMethodCallDelegate(instance, channel: channel1)
    let channel2 = FlutterMethodChannel(name: legacyChannelName, binaryMessenger: messenger)
    registrar.addMethodCallDelegate(instance, channel: channel2)
    let sttChannel = FlutterMethodChannel(name: voiceDictationChannelName, binaryMessenger: messenger)
    instance.voiceDictationChannel = sttChannel
    registrar.addMethodCallDelegate(instance, channel: sttChannel)
  }

  private static func sanitizeInboundShareUri(_ rawValue: String) -> String? {
    let trimmed = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, let parsed = URL(string: trimmed), let scheme = parsed.scheme?.lowercased() else {
      return nil
    }
    if scheme == "http" || scheme == "https" {
      guard let host = parsed.host, !host.isEmpty else { return nil }
      return parsed.absoluteString
    }
    guard scheme == "file", parsed.isFileURL else { return nil }
    let resolved = parsed.standardizedFileURL.resolvingSymlinksInPath()
    let resolvedPath = resolved.path
    let tmpRoot = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
      .standardizedFileURL.resolvingSymlinksInPath().path
    let tmpPrefix = tmpRoot.hasSuffix("/") ? tmpRoot : (tmpRoot + "/")
    if resolvedPath.hasPrefix(tmpPrefix) && resolvedPath.count > tmpPrefix.count {
      return resolved.absoluteString
    }
    if let docsUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
      let inboxRoot = docsUrl.appendingPathComponent("Inbox", isDirectory: true)
        .standardizedFileURL.resolvingSymlinksInPath().path
      let inboxPrefix = inboxRoot.hasSuffix("/") ? inboxRoot : (inboxRoot + "/")
      if resolvedPath.hasPrefix(inboxPrefix) && resolvedPath.count > inboxPrefix.count {
        return resolved.absoluteString
      }
    }
    return nil
  }

  public static func handleInboundUrl(_ url: URL) -> Bool {
    guard url.scheme?.lowercased() == "ferrislm" else { return false }
    let host = url.host?.lowercased() ?? ""
    let isShare = (host == "share" || host == "share-sheet")
    guard isShare || host == "intent-result" || host == "x-callback-url" || host == "shortcut-result" else {
      return false
    }
    let components = URLComponents(url: url, resolvingAgainstBaseURL: false)
    var queryMap: [String: String] = [:]
    var sharedUris: [String] = []
    for item in components?.queryItems ?? [] {
      if let val = item.value {
        if isShare, item.name == "uri" {
          if sharedUris.count < maxSharedUris, let safeUri = sanitizeInboundShareUri(val) {
            sharedUris.append(safeUri)
          }
        } else {
          queryMap[item.name] = val
        }
      }
    }
    let rawText = queryMap["text"] ?? queryMap["result"] ?? ""
    let selectedText = rawText.count > maxInboundTextChars ? String(rawText.prefix(maxInboundTextChars)) : rawText
    if !isShare {
      let pathTail = url.lastPathComponent.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
      let corrId = (queryMap["intent_id"] ?? (pathTail.hasPrefix("int_") ? pathTail : "")).trimmingCharacters(in: .whitespacesAndNewlines)
      if !corrId.isEmpty {
        if completedIntentResults.count >= maxBufferedEvents {
          completedIntentResults.removeFirst(completedIntentResults.count - maxBufferedEvents + 1)
        }
        completedIntentResults.append([
          "intent_id": corrId,
          "resolved_handler": "com.apple.shortcuts",
          "result_code": 0,
          "data_uri": url.absoluteString,
          "extras": queryMap,
          "tainted": true,
        ])
        return true
      }
    }
    if isShare && selectedText.isEmpty && sharedUris.isEmpty {
      return false
    }
    intentSeq += 1
    let intentId = String(format: "int_%04d", intentSeq)
    let instruction = queryMap["instruction"] ?? queryMap["prompt"] ?? host
    if pendingAiIntents.count >= maxBufferedEvents {
      pendingAiIntents.removeFirst(pendingAiIntents.count - maxBufferedEvents + 1)
    }
    pendingAiIntents.append([
      "intent_id": intentId,
      "kind": isShare ? "share_sheet_payload" : "automation_trigger",
      "source_package": isShare ? "com.apple.UIKit.activity.Share" : "com.apple.shortcuts",
      "instruction": instruction,
      "selected_text": selectedText,
      "shared_uris": isShare ? sharedUris : [url.absoluteString],
      "expects_reply": false,
      "tainted": true,
    ])
    return true
  }

  public func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
    lastKnownLocation = locations.last
  }

  public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    let args = call.arguments as? [String: Any] ?? [:]
    switch call.method {
    case "device_status", "device_get_status": handleDeviceStatus(result: result)
    case "device_info", "device_get_info": handleDeviceInfo(result: result)
    case "calendar_query", "calendar_list_events": handleCalendarQuery(method: call.method, args: args, result: result)
    case "calendar_create", "calendar_create_event": handleCalendarCreate(args: args, result: result)
    case "contacts_search": handleContactsSearch(args: args, result: result)
    case "device_location", "device_get_location": handleDeviceLocation(method: call.method, args: args, result: result)
    case "media_ocr": handleMediaOcr(args: args, result: result)
    case "health_summary": handleHealthSummary(args: args, result: result)
    case "app_open_intent": handleAppOpenIntent(args: args, result: result)
    case "ios_shortcut": handleIosShortcut(args: args, result: result)
    case "ios_live_activity": handleIosLiveActivity(args: args, result: result)
    case "drain_share_sheet_intents": handleDrainShareSheetIntents(result: result)
    case "mobile_events_poll": handleMobileEventsPoll(args: args, result: result)
    case "ai_intent_reply": handleAiIntentReply(args: args, result: result)
    case "device_capture_media": handleDeviceCaptureMedia(args: args, result: result)
    case "device_schedule_notification": handleDeviceScheduleNotification(args: args, result: result)
    case "os_local_model_availability": handleOsLocalModelAvailability(result: result)
    case "os_local_model_generate", "os_local_model_stream": handleOsLocalModelGenerate(args: args, result: result)
    case "startRecording", "speech_to_text_start": handleStartSpeechRecording(result: result)
    case "stopRecording", "speech_to_text_stop": handleStopSpeechRecording(result: result)
    case "transcribeWav", "speech_to_text_transcribe": handleTranscribeWav(args: args, result: result)
    default: result(FlutterMethodNotImplemented)
    }
  }
}
