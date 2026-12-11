import Flutter
import UIKit

/// Bridges iOS 27.1+ iPhone Duo foldable geometry (`UIHingeInteraction` + `UIView.ReservedRegion`)
/// to Flutter over `com.ferrislm.app/foldable_posture` and `.../events`.
///
/// Compiles cleanly on both Xcode 27.1+ (`iPhoneOS27.1+` SDK, Swift 6.4+) and older Xcode toolchains
/// via `#if compiler(>=6.4)` and runtime `if #available(iOS 27.1, *)` guards. On slab devices or
/// older iOS releases, reports `hasHinge: false`, `status: "unknown"`, and empty reserved regions.
final class FoldablePosturePlugin: NSObject, FlutterPlugin, FlutterStreamHandler {
  static let shared = FoldablePosturePlugin()

  static let methodChannelName = "com.ferrislm.app/foldable_posture"
  static let eventChannelName = "com.ferrislm.app/foldable_posture/events"
  static let methodGetPosture = "getPosture"

  private var methodChannel: FlutterMethodChannel?
  private var eventChannel: FlutterEventChannel?
  private var eventSink: FlutterEventSink?
  private weak var observedView: UIView?
  private var attachedInteraction: AnyObject?
  private var boundsObservation: NSKeyValueObservation?
  private var orientationObserver: NSObjectProtocol?

  private(set) var hasHinge: Bool = false
  private(set) var currentStatusName: String = "unknown"
  private var currentAngleRad: Double?
  private var lastEmittedSignature: String = ""

  deinit {
    boundsObservation?.invalidate()
    boundsObservation = nil
    if let observer = orientationObserver {
      NotificationCenter.default.removeObserver(observer)
      orientationObserver = nil
    }
  }

  static func register(with registrar: FlutterPluginRegistrar) {
    let instance = shared
    let messenger = registrar.messenger()
    let methodChannel = FlutterMethodChannel(
      name: methodChannelName,
      binaryMessenger: messenger
    )
    let eventChannel = FlutterEventChannel(
      name: eventChannelName,
      binaryMessenger: messenger
    )
    instance.methodChannel = methodChannel
    instance.eventChannel = eventChannel
    registrar.addMethodCallDelegate(instance, channel: methodChannel)
    eventChannel.setStreamHandler(instance)
    DispatchQueue.main.async {
      instance.attachToActiveSceneIfNeeded()
    }
  }

  func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    switch call.method {
    case Self.methodGetPosture:
      DispatchQueue.main.async { [weak self] in
        guard let self = self else {
          result(Self.defaultPayload())
          return
        }
        self.attachToActiveSceneIfNeeded()
        result(self.buildPayload())
      }
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  func onListen(withArguments arguments: Any?, eventSink events: @escaping FlutterEventSink) -> FlutterError? {
    eventSink = events
    lastEmittedSignature = ""
    DispatchQueue.main.async { [weak self] in
      guard let self = self else { return }
      self.attachToActiveSceneIfNeeded()
      self.emitCurrentPosture(force: true)
    }
    return nil
  }

  func onCancel(withArguments arguments: Any?) -> FlutterError? {
    eventSink = nil
    lastEmittedSignature = ""
    return nil
  }

  func attach(to view: UIView?) {
    DispatchQueue.main.async { [weak self] in
      guard let self = self, let targetView = view else { return }
      self.attachOnMain(to: targetView)
    }
  }

  func refreshReservedRegions() {
    DispatchQueue.main.async { [weak self] in
      guard let self = self else { return }
      self.attachToActiveSceneIfNeeded()
      self.emitCurrentPosture(force: false)
    }
  }

  private func attachToActiveSceneIfNeeded() {
    if observedView != nil && observedView?.window != nil {
      return
    }
    let windowScenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
    let activeScene = windowScenes.first { $0.activationState == .foregroundActive } ?? windowScenes.first
    let keyWindow = activeScene?.windows.first { $0.isKeyWindow } ?? activeScene?.windows.first
    if let rootView = keyWindow?.rootViewController?.view {
      attachOnMain(to: rootView)
    }
  }

  private func attachOnMain(to view: UIView) {
    if observedView === view && attachedInteraction != nil {
      emitCurrentPosture(force: false)
      return
    }
    detachInteractionOnMain()
    observedView = view

    // Re-query reservedRegions after Auto Layout updates view bounds on fold/unfold,
    // rotation, or iPadOS-style Split View / Stage Manager resizing.
    boundsObservation = view.observe(\.bounds, options: [.new]) { [weak self] _, _ in
      guard let self = self else { return }
      if Thread.isMainThread {
        self.emitCurrentPosture(force: false)
      } else {
        DispatchQueue.main.async { [weak self] in
          self?.emitCurrentPosture(force: false)
        }
      }
    }

    if orientationObserver == nil {
      orientationObserver = NotificationCenter.default.addObserver(
        forName: UIDevice.orientationDidChangeNotification,
        object: nil,
        queue: .main
      ) { [weak self] _ in
        self?.emitCurrentPosture(force: false)
      }
    }

    #if compiler(>=6.4)
    if #available(iOS 27.1, *) {
      let interaction = UIHingeInteraction { [weak self] _, update in
        guard let self = self else { return }
        if let hinge = update.hinge {
          self.hasHinge = true
          self.currentStatusName = Self.mapHingeStatus(hinge.status)
          let angle = Double(hinge.angle)
          self.currentAngleRad = angle.isFinite ? angle : nil
        } else {
          self.hasHinge = false
          self.currentStatusName = "unknown"
          self.currentAngleRad = nil
        }
        self.emitCurrentPosture(force: false)
      }
      view.addInteraction(interaction)
      attachedInteraction = interaction
    }
    #endif

    emitCurrentPosture(force: false)
  }

  private func detachInteractionOnMain() {
    boundsObservation?.invalidate()
    boundsObservation = nil
    if let observer = orientationObserver {
      NotificationCenter.default.removeObserver(observer)
      orientationObserver = nil
    }
    #if compiler(>=6.4)
    if #available(iOS 27.1, *),
       let existing = attachedInteraction as? UIHingeInteraction,
       let prevView = observedView
    {
      prevView.removeInteraction(existing)
    }
    #endif
    attachedInteraction = nil
    observedView = nil
  }

  private func emitCurrentPosture(force: Bool) {
    guard let sink = eventSink else { return }
    let payload = buildPayload()
    let signature = Self.payloadSignature(payload)
    if !force && signature == lastEmittedSignature {
      return
    }
    lastEmittedSignature = signature
    sink(payload)
  }

  private func buildPayload() -> [String: Any] {
    var divisionRects: [[String: Any]] = []
    var occlusionRects: [[String: Any]] = []

    #if compiler(>=6.4)
    if #available(iOS 27.1, *), let view = observedView {
      let divisions = view.reservedRegions(kind: .division, options: [.includeInactive])
      divisionRects = divisions.map { Self.serializeReservedRegion($0) }
      let occlusions = view.reservedRegions(kind: .occlusion)
      occlusionRects = occlusions.map { Self.serializeReservedRegion($0) }
    }
    #endif

    var payload: [String: Any] = [
      "hasHinge": hasHinge || !divisionRects.isEmpty,
      "status": currentStatusName,
      "divisionRegions": divisionRects,
      "occlusionRegions": occlusionRects,
    ]
    if let angle = currentAngleRad, angle.isFinite {
      payload["angleRad"] = angle
    }
    return payload
  }

  static func defaultPayload() -> [String: Any] {
    return [
      "hasHinge": false,
      "status": "unknown",
      "divisionRegions": [[String: Any]](),
      "occlusionRegions": [[String: Any]](),
    ]
  }

  static func payloadSignature(_ payload: [String: Any]) -> String {
    let has = (payload["hasHinge"] as? Bool) ?? false
    let status = (payload["status"] as? String) ?? "unknown"
    let angleBucket: Int
    if let rad = payload["angleRad"] as? Double, rad.isFinite {
      // Bucket to ~1 degree (0.017 rad) so micro sensor jitter does not spam Dart rebuilds.
      angleBucket = Int((rad * 57.2957795).rounded())
    } else {
      angleBucket = -1
    }
    let divs = (payload["divisionRegions"] as? [[String: Any]]) ?? []
    let occs = (payload["occlusionRegions"] as? [[String: Any]]) ?? []
    let divSig = divs.map { regionSig($0) }.joined(separator: ";")
    let occSig = occs.map { regionSig($0) }.joined(separator: ";")
    return "\(has)|\(status)|\(angleBucket)|\(divSig)|\(occSig)"
  }

  private static func safeRoundedInt(_ value: Any?) -> Int {
    guard let raw = value as? Double, raw.isFinite else {
      return 0
    }
    return Int(raw.rounded())
  }

  private static func regionSig(_ r: [String: Any]) -> String {
    let x = safeRoundedInt(r["x"])
    let y = safeRoundedInt(r["y"])
    let w = safeRoundedInt(r["width"])
    let h = safeRoundedInt(r["height"])
    let a = (r["isActive"] as? Bool) ?? false
    let mt = safeRoundedInt(r["marginTop"])
    let ml = safeRoundedInt(r["marginLeft"])
    let mb = safeRoundedInt(r["marginBottom"])
    let mr = safeRoundedInt(r["marginRight"])
    return "\(x),\(y),\(w),\(h),\(a),\(mt),\(ml),\(mb),\(mr)"
  }

  #if compiler(>=6.4)
  @available(iOS 27.1, *)
  private static func mapHingeStatus(_ status: UIHinge.Status) -> String {
    switch status {
    case .unknown:
      return "unknown"
    case .closed:
      return "closed"
    case .partiallyOpen:
      return "partiallyOpen"
    case .fullyOpen:
      return "fullyOpen"
    @unknown default:
      return "unknown"
    }
  }

  @available(iOS 27.1, *)
  private static func serializeReservedRegion(_ region: UIView.ReservedRegion) -> [String: Any] {
    return [
      "x": Double(region.frame.origin.x),
      "y": Double(region.frame.origin.y),
      "width": Double(region.frame.size.width),
      "height": Double(region.frame.size.height),
      "isActive": region.isActive,
      "marginTop": Double(region.margins.top),
      "marginLeft": Double(region.margins.left),
      "marginBottom": Double(region.margins.bottom),
      "marginRight": Double(region.margins.right),
    ]
  }
  #endif
}
