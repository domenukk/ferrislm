import AVFoundation
import Contacts
import CoreLocation
import CoreMotion
import EventKit
import Flutter
import Photos
import UIKit
import UserNotifications

private enum PluginRegistrarName {
  static let storageAccess = "StorageAccessPlugin"
  static let hostDeviceBridge = "HostDeviceBridgePlugin"
  static let scheduledScriptBackgroundTask = "ScheduledScriptBackgroundTask"
  static let memoryLimiterBridge = "MemoryLimiterBridge"
  static let flutterTts = "FlutterTtsBridge"
  static let clipboardBridge = "ClipboardBridge"
  static let runtimePermissions = "RuntimePermissionsBridge"
  static let cameraCapture = "CameraCaptureBridge"
  static let iosService = "IosServiceBridge"
  static let clusterWorkerKeepAwake = "ClusterWorkerKeepAwakeBridge"
  static let deepLinkBridge = "DeepLinkBridge"
  static let foldablePosture = "FoldablePosturePlugin"
  static let platformPickerLauncher = "PlatformPickerLauncherPlugin"
}

private enum DeepLinkChannelConfig {
  static let channelName = "com.ferrislm.app/deeplink"
  static let scheme = "flm"
  static let altScheme = "ferrislm"
  static let methodOnDeepLink = "onDeepLink"
  static let methodConsumeInitial = "consumeInitialDeepLink"

  static func isSupportedScheme(_ rawScheme: String?) -> Bool {
    guard let lower = rawScheme?.lowercased() else { return false }
    return lower == scheme || lower == altScheme
  }
}

private enum RuntimePermissionChannelConfig {
  static let channelName = "com.ferrislm.app/runtime_permissions"
  static let methodCheck = "checkPermission"
  static let methodRequest = "requestPermission"
  static let argIosPermissionKey = "iosPermissionKey"
  static let argKind = "kind"
  static let payloadStatus = "status"
  static let payloadKind = "kind"
  static let payloadMessage = "message"
  static let statusGranted = "granted"
  static let statusDenied = "denied"
  static let statusPermanentlyDenied = "permanently_denied"
  static let statusNotDetermined = "not_determined"
  static let statusUnsupported = "unsupported"
  static let keyMicrophone = "microphone"
  static let keyCamera = "camera"
  static let keyCameraWithMicrophone = "camera_with_microphone"
  static let keyPhotoLibrary = "photo_library"
  static let keyMediaLibrary = "media_library"
  static let keyNotifications = "notifications"
  static let keyCalendar = "calendar"
  static let keyContacts = "contacts"
  static let keyLocation = "location"
  static let keyMotion = "motion"
  static let motionProbeLookbackSeconds: TimeInterval = -60
}

private enum TtsChannelConfig {
  static let channelName = "flutter_tts"
  static let namespacedChannelName = "com.ferrislm.app/flutter_tts"
  static let methodSpeak = "speak"
  static let methodStop = "stop"
  static let methodSetSpeechRate = "setSpeechRate"
}

private enum ClipboardChannelConfig {
  static let channelName = "com.ferrislm.app/clipboard"
  static let methodGetClipboardImage = "getClipboardImage"
}

private enum CameraCaptureChannelConfig {
  static let channelName = "com.ferrislm.app/camera_capture"
  static let methodCapturePhoto = "capturePhoto"
  static let methodCaptureVideo = "captureVideo"
}

private enum MemoryLimiterChannelConfig {
  static let channelName = "com.ferrislm.app/memory_limiter"
}

private enum IosServiceChannelConfig {
  static let channelName = "com.ferrislm.app/service"
  static let methodStartTurnService = "startTurnService"
  static let methodStopTurnService = "stopTurnService"
  static let methodSetKeepScreenAwake = "setKeepScreenAwake"
  static let methodGetStorageStats = "getStorageStats"
  static let argEnabled = "enabled"
  static let payloadTotalBytes = "totalBytes"
  static let payloadAvailableBytes = "availableBytes"
  static let errorStorageStatsFailed = "STORAGE_STATS_FAILED"
  static let backgroundTaskName = "com.ferrislm.activeDownloadOrTurn"
}

private enum MemoryLimiterMethod: String {
  case onTrimMemory = "onTrimMemory"
  case getHistoricalExitReasons = "getHistoricalExitReasons"
}

private enum MemoryLimiterPayloadKey {
  static let level = "level"
  static let source = "source"
}

private enum MemoryTrimLevel: Int {
  case runningLow = 10
  case runningCritical = 15
}

private enum MemoryTrimSource: String {
  case didReceiveMemoryWarning = "iOS.didReceiveMemoryWarning"
  case dispatchPressureWarning = "iOS.DispatchSourceMemoryPressure.warning"
  case dispatchPressureCritical = "iOS.DispatchSourceMemoryPressure.critical"
}

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate, UIImagePickerControllerDelegate, UINavigationControllerDelegate, CLLocationManagerDelegate, AVSpeechSynthesizerDelegate {
  private var memoryLimiterChannel: FlutterMethodChannel?
  private var deepLinkChannel: FlutterMethodChannel?
  private var pendingDeepLinkUri: String?
  private var lastForwardedDeepLinkUri: String?
  private var lastForwardedDeepLinkUptimeNs: UInt64 = 0
  private var memoryPressureSource: DispatchSourceMemoryPressure?
  private let speechSynthesizer = AVSpeechSynthesizer()
  private var ttsSpeechRateScale: Float = 1.0
  private var pendingTtsResult: FlutterResult?
  private var pendingTtsUtteranceId: ObjectIdentifier?
  private let permissionEventStore = EKEventStore()
  private let permissionContactStore = CNContactStore()
  private let permissionMotionManager = CMMotionActivityManager()
  private lazy var permissionLocationManager: CLLocationManager = {
    let manager = CLLocationManager()
    manager.delegate = self
    return manager
  }()
  private var pendingLocationPermissionCallbacks: [(CLAuthorizationStatus) -> Void] = []
  private var pendingCameraResult: FlutterResult?
  private var pendingCameraIsVideo: Bool = false
  private var activeBackgroundTaskId: UIBackgroundTaskIdentifier = .invalid
  private var isTurnActive: Bool = false
  private var explicitKeepAwake: Bool = false

  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    // BGTaskScheduler requires launch handlers to be registered before launch finishes.
    ScheduledScriptBackgroundTask.registerLaunchHandler()
    HeadlessWebViewBridge.register()
    ClusterWorkerKeepAwakeBridge.shared.onPolicyChanged = { [weak self] in
      self?.syncIdleTimerState(UIApplication.shared)
    }
    setupMemoryPressureMonitor()
    let launched = super.application(application, didFinishLaunchingWithOptions: launchOptions)
    syncIdleTimerState(application)
    return launched
  }

  override func applicationDidBecomeActive(_ application: UIApplication) {
    super.applicationDidBecomeActive(application)
    handleSceneWillEnterForeground(application)
  }

  override func applicationDidEnterBackground(_ application: UIApplication) {
    super.applicationDidEnterBackground(application)
    handleSceneDidEnterBackground(application)
  }

  func handleSceneWillEnterForeground(_ application: UIApplication) {
    endActiveBackgroundTask(application)
    syncIdleTimerState(application)
  }

  func handleSceneDidEnterBackground(_ application: UIApplication) {
    if isTurnActive || explicitKeepAwake || ClusterWorkerKeepAwakeBridge.shared.shouldDisableIdleTimer {
      beginOrRenewBackgroundTask(application)
    }
  }

  override func applicationWillTerminate(_ application: UIApplication) {
    HeadlessWebViewBridge.unregister()
    ClusterWorkerKeepAwakeBridge.shared.handleApplicationWillTerminate(application)
    super.applicationWillTerminate(application)
  }

  func forwardInboundDeepLink(_ url: URL) {
    _ = HostDeviceBridgePlugin.handleInboundUrl(url)
    guard DeepLinkChannelConfig.isSupportedScheme(url.scheme) else {
      return
    }
    let rawUri = url.absoluteString
    let nowNs = DispatchTime.now().uptimeNanoseconds
    if lastForwardedDeepLinkUri == rawUri,
      nowNs >= lastForwardedDeepLinkUptimeNs,
      nowNs - lastForwardedDeepLinkUptimeNs < 250_000_000
    {
      return
    }
    lastForwardedDeepLinkUri = rawUri
    lastForwardedDeepLinkUptimeNs = nowNs
    if let channel = deepLinkChannel {
      DispatchQueue.main.async {
        channel.invokeMethod(DeepLinkChannelConfig.methodOnDeepLink, arguments: rawUri)
      }
    } else {
      pendingDeepLinkUri = rawUri
    }
  }

  private func syncIdleTimerState(_ application: UIApplication) {
    let shouldStayAwake =
      isTurnActive
      || explicitKeepAwake
      || ClusterWorkerKeepAwakeBridge.shared.shouldDisableIdleTimer
      || activeBackgroundTaskId != .invalid
    application.isIdleTimerDisabled = shouldStayAwake
  }

  private func beginOrRenewBackgroundTask(_ application: UIApplication) {
    endActiveBackgroundTask(application)
    activeBackgroundTaskId = application.beginBackgroundTask(
      withName: IosServiceChannelConfig.backgroundTaskName
    ) { [weak self] in
      self?.endActiveBackgroundTask(application)
    }
    syncIdleTimerState(application)
  }

  private func endActiveBackgroundTask(_ application: UIApplication) {
    if activeBackgroundTaskId != .invalid {
      application.endBackgroundTask(activeBackgroundTaskId)
      activeBackgroundTaskId = .invalid
    }
    syncIdleTimerState(application)
  }

  override func application(
    _ app: UIApplication,
    open url: URL,
    options: [UIApplication.OpenURLOptionsKey: Any] = [:]
  ) -> Bool {
    if DeepLinkChannelConfig.isSupportedScheme(url.scheme) {
      forwardInboundDeepLink(url)
      return true
    }
    if HostDeviceBridgePlugin.handleInboundUrl(url) {
      return true
    }
    return super.application(app, open: url, options: options)
  }

  private func resolvePendingTtsResult(matching utteranceId: ObjectIdentifier? = nil) {
    let finish = { [weak self] in
      guard let self = self else { return }
      if let utteranceId = utteranceId,
         let activeId = self.pendingTtsUtteranceId,
         utteranceId != activeId {
        return
      }
      self.pendingTtsUtteranceId = nil
      if let pending = self.pendingTtsResult {
        self.pendingTtsResult = nil
        pending(1)
      }
    }
    if Thread.isMainThread {
      finish()
    } else {
      DispatchQueue.main.async(execute: finish)
    }
  }

  func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
    resolvePendingTtsResult(matching: ObjectIdentifier(utterance))
  }

  func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
    resolvePendingTtsResult(matching: ObjectIdentifier(utterance))
  }

  private func handleTtsCall(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    if speechSynthesizer.delegate !== self {
      speechSynthesizer.delegate = self
    }
    switch call.method {
    case TtsChannelConfig.methodSetSpeechRate:
      if let num = call.arguments as? NSNumber {
        ttsSpeechRateScale = min(4.0, max(0.25, num.floatValue))
      } else if let dict = call.arguments as? [String: Any], let num = dict["rate"] as? NSNumber {
        ttsSpeechRateScale = min(4.0, max(0.25, num.floatValue))
      }
      result(1)
    case TtsChannelConfig.methodSpeak:
      let text: String
      let rateScale: Float
      if let s = call.arguments as? String {
        text = s
        rateScale = ttsSpeechRateScale
      } else if let dict = call.arguments as? [String: Any] {
        text = (dict["text"] as? String) ?? ""
        if let explicitRate = dict["rate"] as? NSNumber {
          ttsSpeechRateScale = min(4.0, max(0.25, explicitRate.floatValue))
        }
        rateScale = ttsSpeechRateScale
      } else {
        text = ""
        rateScale = ttsSpeechRateScale
      }
      if text.isEmpty {
        result(1)
        return
      }
      resolvePendingTtsResult()
      if speechSynthesizer.isSpeaking || speechSynthesizer.isPaused {
        speechSynthesizer.stopSpeaking(at: .immediate)
      }
      do {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try session.setActive(true)
      } catch {
        NSLog("[TTS] AVAudioSession configuration failed: \(error.localizedDescription)")
      }
      let utterance = AVSpeechUtterance(string: text)
      utterance.rate = min(
        AVSpeechUtteranceMaximumSpeechRate,
        max(AVSpeechUtteranceMinimumSpeechRate, AVSpeechUtteranceDefaultSpeechRate * rateScale)
      )
      pendingTtsUtteranceId = ObjectIdentifier(utterance)
      pendingTtsResult = result
      speechSynthesizer.speak(utterance)
    case TtsChannelConfig.methodStop:
      if speechSynthesizer.isSpeaking || speechSynthesizer.isPaused {
        speechSynthesizer.stopSpeaking(at: .immediate)
      }
      resolvePendingTtsResult()
      result(1)
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    HeadlessWebViewBridge.register()
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)
    if let storageRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.storageAccess
    ) {
      StorageAccessPlugin.register(with: storageRegistrar)
    }
    if let bridgeRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.hostDeviceBridge
    ) {
      HostDeviceBridgePlugin.register(with: bridgeRegistrar)
    }
    if let foldableRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.foldablePosture
    ) {
      FoldablePosturePlugin.register(with: foldableRegistrar)
    }
    if let pickerLauncherRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.platformPickerLauncher
    ) {
      PlatformPickerLauncherPlugin.register(with: pickerLauncherRegistrar)
    }
    if let wakeupRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.scheduledScriptBackgroundTask
    ) {
      ScheduledScriptBackgroundTask.register(with: wakeupRegistrar)
    }
    if let ttsRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.flutterTts
    ) {
      for channelName in [TtsChannelConfig.channelName, TtsChannelConfig.namespacedChannelName] {
        let ttsChannel = FlutterMethodChannel(
          name: channelName,
          binaryMessenger: ttsRegistrar.messenger()
        )
        ttsChannel.setMethodCallHandler { [weak self] call, result in
          guard let self = self else {
            result(1)
            return
          }
          self.handleTtsCall(call, result: result)
        }
      }
    }
    if let clipboardRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.clipboardBridge
    ) {
      let clipboardChannel = FlutterMethodChannel(
        name: ClipboardChannelConfig.channelName,
        binaryMessenger: clipboardRegistrar.messenger()
      )
      clipboardChannel.setMethodCallHandler { call, result in
        guard call.method == ClipboardChannelConfig.methodGetClipboardImage else {
          result(FlutterMethodNotImplemented)
          return
        }
        guard UIPasteboard.general.hasImages,
              let image = UIPasteboard.general.image,
              let png = image.pngData() else {
          result(nil)
          return
        }
        result(FlutterStandardTypedData(bytes: png))
      }
    }
    if let cameraRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.cameraCapture
    ) {
      let cameraChannel = FlutterMethodChannel(
        name: CameraCaptureChannelConfig.channelName,
        binaryMessenger: cameraRegistrar.messenger()
      )
      cameraChannel.setMethodCallHandler { [weak self] call, result in
        guard let self = self else {
          result(FlutterMethodNotImplemented)
          return
        }
        switch call.method {
        case CameraCaptureChannelConfig.methodCapturePhoto:
          self.handleIosCameraCapture(isVideo: false, result: result)
        case CameraCaptureChannelConfig.methodCaptureVideo:
          self.handleIosCameraCapture(isVideo: true, result: result)
        default:
          result(FlutterMethodNotImplemented)
        }
      }
    }
    if let permRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.runtimePermissions
    ) {
      let permChannel = FlutterMethodChannel(
        name: RuntimePermissionChannelConfig.channelName,
        binaryMessenger: permRegistrar.messenger()
      )
      permChannel.setMethodCallHandler { [weak self] call, result in
        guard let self = self else {
          result([RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied])
          return
        }
        let args = call.arguments as? [String: Any]
        let iosKey = (args?[RuntimePermissionChannelConfig.argIosPermissionKey] as? String) ?? ""
        let kind = (args?[RuntimePermissionChannelConfig.argKind] as? String) ?? iosKey
        switch call.method {
        case RuntimePermissionChannelConfig.methodCheck:
          self.checkIosPermission(iosKey: iosKey, kind: kind, result: result)
        case RuntimePermissionChannelConfig.methodRequest:
          self.requestIosPermissionJustInTime(iosKey: iosKey, kind: kind, result: result)
        default:
          result(FlutterMethodNotImplemented)
        }
      }
    }
    if let limiterRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.memoryLimiterBridge
    ) {
      let channel = FlutterMethodChannel(
        name: MemoryLimiterChannelConfig.channelName,
        binaryMessenger: limiterRegistrar.messenger()
      )
      channel.setMethodCallHandler { call, result in
        guard let method = MemoryLimiterMethod(rawValue: call.method) else {
          result(FlutterMethodNotImplemented)
          return
        }
        switch method {
        case .getHistoricalExitReasons:
          result([])
        case .onTrimMemory:
          result(FlutterMethodNotImplemented)
        }
      }
      memoryLimiterChannel = channel
    }
    if let clusterRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.clusterWorkerKeepAwake
    ) {
      ClusterWorkerKeepAwakeBridge.register(with: clusterRegistrar)
    }
    if let serviceRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.iosService
    ) {
      let serviceChannel = FlutterMethodChannel(
        name: IosServiceChannelConfig.channelName,
        binaryMessenger: serviceRegistrar.messenger()
      )
      serviceChannel.setMethodCallHandler { [weak self] call, result in
        if ClusterWorkerKeepAwakeBridge.shared.handleIfSupported(call, result: result) {
          return
        }
        switch call.method {
        case IosServiceChannelConfig.methodStartTurnService:
          self?.isTurnActive = true
          self?.syncIdleTimerState(UIApplication.shared)
          result(true)
        case IosServiceChannelConfig.methodStopTurnService:
          self?.isTurnActive = false
          self?.endActiveBackgroundTask(UIApplication.shared)
          result(true)
        case IosServiceChannelConfig.methodSetKeepScreenAwake:
          let args = call.arguments as? [String: Any]
          let enabled =
            (args?[IosServiceChannelConfig.argEnabled] as? Bool)
            ?? (call.arguments as? Bool)
            ?? false
          self?.explicitKeepAwake = enabled
          self?.syncIdleTimerState(UIApplication.shared)
          result(true)
        case IosServiceChannelConfig.methodGetStorageStats:
          do {
            let attrs = try FileManager.default.attributesOfFileSystem(
              forPath: NSHomeDirectory()
            )
            let totalBytes = (attrs[.systemSize] as? NSNumber)?.int64Value ?? 0
            let freeBytes = (attrs[.systemFreeSize] as? NSNumber)?.int64Value ?? 0
            result([
              IosServiceChannelConfig.payloadTotalBytes: totalBytes,
              IosServiceChannelConfig.payloadAvailableBytes: freeBytes,
            ])
          } catch {
            result(
              FlutterError(
                code: IosServiceChannelConfig.errorStorageStatsFailed,
                message: error.localizedDescription,
                details: nil
              )
            )
          }
        default:
          result(FlutterMethodNotImplemented)
        }
      }
    }
    if let deepLinkRegistrar = engineBridge.pluginRegistry.registrar(
      forPlugin: PluginRegistrarName.deepLinkBridge
    ) {
      let channel = FlutterMethodChannel(
        name: DeepLinkChannelConfig.channelName,
        binaryMessenger: deepLinkRegistrar.messenger()
      )
      channel.setMethodCallHandler { [weak self] call, result in
        if call.method == DeepLinkChannelConfig.methodConsumeInitial {
          let uri = self?.pendingDeepLinkUri
          self?.pendingDeepLinkUri = nil
          result(uri)
        } else {
          result(FlutterMethodNotImplemented)
        }
      }
      deepLinkChannel = channel
      if let buffered = pendingDeepLinkUri {
        pendingDeepLinkUri = nil
        DispatchQueue.main.async {
          channel.invokeMethod(DeepLinkChannelConfig.methodOnDeepLink, arguments: buffered)
        }
      }
    }
  }

  private func handleIosCameraCapture(isVideo: Bool, result: @escaping FlutterResult) {
    let iosKey = isVideo
      ? RuntimePermissionChannelConfig.keyCameraWithMicrophone
      : RuntimePermissionChannelConfig.keyCamera
    requestIosPermissionJustInTime(iosKey: iosKey, kind: iosKey) { [weak self] permOutcome in
      guard let self = self else {
        result(nil)
        return
      }
      guard let dict = permOutcome as? [String: Any],
            (dict[RuntimePermissionChannelConfig.payloadStatus] as? String) ==
              RuntimePermissionChannelConfig.statusGranted else {
        result(
          FlutterError(
            code: "PERMISSION_DENIED",
            message: isVideo
              ? "Camera and Microphone permissions are required for video capture."
              : "Camera permission is required for photo capture.",
            details: nil
          )
        )
        return
      }
      if !UIImagePickerController.isSourceTypeAvailable(.camera) {
        result(
          FlutterError(
            code: "CAMERA_UNAVAILABLE",
            message: "Camera hardware is not available on this device.",
            details: nil
          )
        )
        return
      }
      // Under the UIScene lifecycle the window belongs to the scene, so `self.window` is nil.
      let sceneRootVC = UIApplication.shared.connectedScenes
        .compactMap { ($0 as? UIWindowScene)?.keyWindow?.rootViewController }
        .first
      guard let rootVC = sceneRootVC ?? self.window?.rootViewController else {
        result(
          FlutterError(
            code: "NO_VIEW_CONTROLLER",
            message: "No root view controller available to present camera.",
            details: nil
          )
        )
        return
      }
      if let prior = self.pendingCameraResult {
        self.pendingCameraResult = nil
        prior(nil)
      }
      let picker = UIImagePickerController()
      picker.sourceType = .camera
      picker.mediaTypes = isVideo ? ["public.movie"] : ["public.image"]
      picker.delegate = self
      self.pendingCameraResult = result
      self.pendingCameraIsVideo = isVideo
      rootVC.present(picker, animated: true)
    }
  }

  func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
    picker.dismiss(animated: true)
    let callback = pendingCameraResult
    pendingCameraResult = nil
    callback?(nil)
  }

  func imagePickerController(
    _ picker: UIImagePickerController,
    didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]
  ) {
    picker.dismiss(animated: true)
    let callback = pendingCameraResult
    let isVideo = pendingCameraIsVideo
    pendingCameraResult = nil
    guard let callback = callback else { return }
    if isVideo, let mediaUrl = info[.mediaURL] as? URL {
      do {
        let videoData = try Data(contentsOf: mediaUrl)
        callback([
          "bytes": FlutterStandardTypedData(bytes: videoData),
          "filename": "camera_video.mp4",
        ])
      } catch {
        callback(
          FlutterError(
            code: "CAMERA_CAPTURE_FAILED",
            message: error.localizedDescription,
            details: nil
          )
        )
      }
      return
    }
    if let image = (info[.editedImage] ?? info[.originalImage]) as? UIImage,
       let jpegData = image.jpegData(compressionQuality: 0.92) {
      callback([
        "bytes": FlutterStandardTypedData(bytes: jpegData),
        "filename": "camera_photo.jpg",
      ])
      return
    }
    callback(nil)
  }

  override func applicationDidReceiveMemoryWarning(_ application: UIApplication) {
    HeadlessWebViewBridge.shared.purgeAllSessions()
    notifyMemoryTrim(level: .runningCritical, source: .didReceiveMemoryWarning)
  }

  private func setupMemoryPressureMonitor() {
    let source = DispatchSource.makeMemoryPressureSource(
      eventMask: [.warning, .critical],
      queue: .main
    )
    source.setEventHandler { [weak self] in
      guard let self = self else { return }
      let event = source.data
      if event.contains(.critical) {
        HeadlessWebViewBridge.shared.purgeAllSessions()
        self.notifyMemoryTrim(
          level: .runningCritical,
          source: .dispatchPressureCritical
        )
      } else if event.contains(.warning) {
        self.notifyMemoryTrim(
          level: .runningLow,
          source: .dispatchPressureWarning
        )
      }
    }
    source.resume()
    memoryPressureSource = source
  }

  private func checkIosPermission(
    iosKey: String,
    kind: String,
    result: @escaping FlutterResult
  ) {
    switch iosKey {
    case RuntimePermissionChannelConfig.keyMicrophone:
      let statusStr: String
      switch AVAudioSession.sharedInstance().recordPermission {
      case .granted: statusStr = RuntimePermissionChannelConfig.statusGranted
      case .undetermined: statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      case .denied: statusStr = RuntimePermissionChannelConfig.statusDenied
      @unknown default: statusStr = RuntimePermissionChannelConfig.statusDenied
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyCamera:
      let statusStr: String
      switch AVCaptureDevice.authorizationStatus(for: .video) {
      case .authorized: statusStr = RuntimePermissionChannelConfig.statusGranted
      case .notDetermined: statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      case .denied, .restricted: statusStr = RuntimePermissionChannelConfig.statusDenied
      @unknown default: statusStr = RuntimePermissionChannelConfig.statusDenied
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyCameraWithMicrophone:
      let camStatus = AVCaptureDevice.authorizationStatus(for: .video)
      let micPerm = AVAudioSession.sharedInstance().recordPermission
      let statusStr: String
      if camStatus == .authorized && micPerm == .granted {
        statusStr = RuntimePermissionChannelConfig.statusGranted
      } else if camStatus == .denied || camStatus == .restricted || micPerm == .denied {
        statusStr = RuntimePermissionChannelConfig.statusDenied
      } else {
        statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyPhotoLibrary:
      let statusStr: String
      switch PHPhotoLibrary.authorizationStatus(for: .readWrite) {
      case .authorized, .limited: statusStr = RuntimePermissionChannelConfig.statusGranted
      case .notDetermined: statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      case .denied, .restricted: statusStr = RuntimePermissionChannelConfig.statusDenied
      @unknown default: statusStr = RuntimePermissionChannelConfig.statusDenied
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyMediaLibrary:
      // UIDocumentPickerViewController grants security-scoped file access on user selection without TCC.
      result([
        RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusGranted,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyNotifications:
      UNUserNotificationCenter.current().getNotificationSettings { settings in
        let statusStr: String
        switch settings.authorizationStatus {
        case .authorized, .provisional, .ephemeral:
          statusStr = RuntimePermissionChannelConfig.statusGranted
        case .notDetermined:
          statusStr = RuntimePermissionChannelConfig.statusNotDetermined
        case .denied:
          statusStr = RuntimePermissionChannelConfig.statusDenied
        @unknown default:
          statusStr = RuntimePermissionChannelConfig.statusDenied
        }
        DispatchQueue.main.async {
          result([
            RuntimePermissionChannelConfig.payloadStatus: statusStr,
            RuntimePermissionChannelConfig.payloadKind: kind,
          ])
        }
      }
    case RuntimePermissionChannelConfig.keyCalendar:
      let status = EKEventStore.authorizationStatus(for: .event)
      let statusStr: String
      if #available(iOS 17.0, *), status == .fullAccess {
        statusStr = RuntimePermissionChannelConfig.statusGranted
      } else if status == .authorized {
        statusStr = RuntimePermissionChannelConfig.statusGranted
      } else if status == .notDetermined {
        statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      } else {
        statusStr = RuntimePermissionChannelConfig.statusDenied
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyContacts:
      let status = CNContactStore.authorizationStatus(for: .contacts)
      let statusStr: String
      if #available(iOS 18.0, *), status == .limited {
        statusStr = RuntimePermissionChannelConfig.statusGranted
      } else if status == .authorized {
        statusStr = RuntimePermissionChannelConfig.statusGranted
      } else if status == .notDetermined {
        statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      } else {
        statusStr = RuntimePermissionChannelConfig.statusDenied
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyLocation:
      let status = permissionLocationManager.authorizationStatus
      let statusStr: String
      switch status {
      case .authorizedAlways, .authorizedWhenInUse:
        statusStr = RuntimePermissionChannelConfig.statusGranted
      case .notDetermined:
        statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      case .denied, .restricted:
        statusStr = RuntimePermissionChannelConfig.statusDenied
      @unknown default:
        statusStr = RuntimePermissionChannelConfig.statusDenied
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyMotion:
      guard CMMotionActivityManager.isActivityAvailable() else {
        result([
          RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusUnsupported,
          RuntimePermissionChannelConfig.payloadKind: kind,
        ])
        return
      }
      let statusStr: String
      switch CMMotionActivityManager.authorizationStatus() {
      case .authorized: statusStr = RuntimePermissionChannelConfig.statusGranted
      case .notDetermined: statusStr = RuntimePermissionChannelConfig.statusNotDetermined
      case .denied, .restricted: statusStr = RuntimePermissionChannelConfig.statusDenied
      @unknown default: statusStr = RuntimePermissionChannelConfig.statusDenied
      }
      result([
        RuntimePermissionChannelConfig.payloadStatus: statusStr,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    default:
      result([
        RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusUnsupported,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    }
  }

  private func requestIosPermissionJustInTime(
    iosKey: String,
    kind: String,
    result: @escaping FlutterResult
  ) {
    switch iosKey {
    case RuntimePermissionChannelConfig.keyMicrophone:
      AVAudioSession.sharedInstance().requestRecordPermission { granted in
        DispatchQueue.main.async {
          result([
            RuntimePermissionChannelConfig.payloadStatus: granted
              ? RuntimePermissionChannelConfig.statusGranted
              : RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: granted
              ? nil
              : "iOS Microphone permission was denied in Settings."
          ])
        }
      }
    case RuntimePermissionChannelConfig.keyCamera:
      AVCaptureDevice.requestAccess(for: .video) { granted in
        DispatchQueue.main.async {
          result([
            RuntimePermissionChannelConfig.payloadStatus: granted
              ? RuntimePermissionChannelConfig.statusGranted
              : RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: granted
              ? nil
              : "iOS Camera permission was denied in Settings."
          ])
        }
      }
    case RuntimePermissionChannelConfig.keyCameraWithMicrophone:
      AVCaptureDevice.requestAccess(for: .video) { camGranted in
        AVAudioSession.sharedInstance().requestRecordPermission { micGranted in
          DispatchQueue.main.async {
            let bothGranted = camGranted && micGranted
            result([
              RuntimePermissionChannelConfig.payloadStatus: bothGranted
                ? RuntimePermissionChannelConfig.statusGranted
                : RuntimePermissionChannelConfig.statusDenied,
              RuntimePermissionChannelConfig.payloadKind: kind,
              RuntimePermissionChannelConfig.payloadMessage: bothGranted
                ? nil
                : "iOS Camera and Microphone permissions are required for video capture."
            ])
          }
        }
      }
    case RuntimePermissionChannelConfig.keyPhotoLibrary:
      PHPhotoLibrary.requestAuthorization(for: .readWrite) { status in
        DispatchQueue.main.async {
          let granted = status == .authorized || status == .limited
          result([
            RuntimePermissionChannelConfig.payloadStatus: granted
              ? RuntimePermissionChannelConfig.statusGranted
              : RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: granted
              ? nil
              : "iOS Photo Library access was denied in Settings."
          ])
        }
      }
    case RuntimePermissionChannelConfig.keyMediaLibrary:
      // UIDocumentPickerViewController requires no iOS TCC prompt.
      result([
        RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusGranted,
        RuntimePermissionChannelConfig.payloadKind: kind,
      ])
    case RuntimePermissionChannelConfig.keyNotifications:
      UNUserNotificationCenter.current().requestAuthorization(
        options: [.alert, .sound, .badge]
      ) { granted, error in
        DispatchQueue.main.async {
          result([
            RuntimePermissionChannelConfig.payloadStatus: granted
              ? RuntimePermissionChannelConfig.statusGranted
              : RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: granted
              ? nil
              : (error?.localizedDescription ?? "iOS Notification permission was denied in Settings.")
          ])
        }
      }
    case RuntimePermissionChannelConfig.keyCalendar:
      let completeCalendar: (Bool, Error?) -> Void = { granted, error in
        DispatchQueue.main.async {
          result([
            RuntimePermissionChannelConfig.payloadStatus: granted
              ? RuntimePermissionChannelConfig.statusGranted
              : RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: granted
              ? nil
              : (error?.localizedDescription ?? "iOS Calendar access was denied in Settings.")
          ])
        }
      }
      if #available(iOS 17.0, *) {
        permissionEventStore.requestFullAccessToEvents(completion: completeCalendar)
      } else {
        permissionEventStore.requestAccess(to: .event, completion: completeCalendar)
      }
    case RuntimePermissionChannelConfig.keyContacts:
      permissionContactStore.requestAccess(for: .contacts) { granted, error in
        DispatchQueue.main.async {
          let limitedGranted: Bool
          if #available(iOS 18.0, *) {
            limitedGranted = CNContactStore.authorizationStatus(for: .contacts) == .limited
          } else {
            limitedGranted = false
          }
          let effectiveGranted = granted || limitedGranted
          result([
            RuntimePermissionChannelConfig.payloadStatus: effectiveGranted
              ? RuntimePermissionChannelConfig.statusGranted
              : RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: effectiveGranted
              ? nil
              : (error?.localizedDescription ?? "iOS Contacts access was denied in Settings.")
          ])
        }
      }
    case RuntimePermissionChannelConfig.keyLocation:
      let evaluateLocationOnMain: () -> Void = { [weak self] in
        guard let self = self else {
          result([
            RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: "App delegate deallocated before iOS Location check completed.",
          ])
          return
        }
        let currentStatus = self.permissionLocationManager.authorizationStatus
        switch currentStatus {
        case .authorizedAlways, .authorizedWhenInUse:
          result([
            RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusGranted,
            RuntimePermissionChannelConfig.payloadKind: kind,
          ])
        case .denied, .restricted:
          result([
            RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusPermanentlyDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: "iOS Location access was denied in Settings.",
          ])
        case .notDetermined:
          guard UIApplication.shared.applicationState == .active else {
            result([
              RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
              RuntimePermissionChannelConfig.payloadKind: kind,
              RuntimePermissionChannelConfig.payloadMessage: "iOS Location permission prompt requires the app to be active in the foreground.",
            ])
            return
          }
          DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let servicesEnabled = CLLocationManager.locationServicesEnabled()
            DispatchQueue.main.async {
              guard let self = self else {
                result([
                  RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
                  RuntimePermissionChannelConfig.payloadKind: kind,
                  RuntimePermissionChannelConfig.payloadMessage: "App delegate deallocated before iOS Location prompt completed.",
                ])
                return
              }
              guard servicesEnabled else {
                result([
                  RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
                  RuntimePermissionChannelConfig.payloadKind: kind,
                  RuntimePermissionChannelConfig.payloadMessage: "iOS Location Services are disabled system-wide in Settings.",
                ])
                return
              }
              guard UIApplication.shared.applicationState == .active else {
                result([
                  RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
                  RuntimePermissionChannelConfig.payloadKind: kind,
                  RuntimePermissionChannelConfig.payloadMessage: "iOS Location permission prompt requires the app to be active in the foreground.",
                ])
                return
              }
              let refreshedStatus = self.permissionLocationManager.authorizationStatus
              switch refreshedStatus {
              case .authorizedAlways, .authorizedWhenInUse:
                result([
                  RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusGranted,
                  RuntimePermissionChannelConfig.payloadKind: kind,
                ])
              case .denied, .restricted:
                result([
                  RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusPermanentlyDenied,
                  RuntimePermissionChannelConfig.payloadKind: kind,
                  RuntimePermissionChannelConfig.payloadMessage: "iOS Location access was denied in Settings.",
                ])
              case .notDetermined:
                let wasEmpty = self.pendingLocationPermissionCallbacks.isEmpty
                self.pendingLocationPermissionCallbacks.append { resolvedStatus in
                  let granted = resolvedStatus == .authorizedAlways || resolvedStatus == .authorizedWhenInUse
                  result([
                    RuntimePermissionChannelConfig.payloadStatus: granted
                      ? RuntimePermissionChannelConfig.statusGranted
                      : RuntimePermissionChannelConfig.statusDenied,
                    RuntimePermissionChannelConfig.payloadKind: kind,
                    RuntimePermissionChannelConfig.payloadMessage: granted
                      ? nil
                      : "iOS Location access was denied in Settings.",
                  ])
                }
                if wasEmpty {
                  self.permissionLocationManager.requestWhenInUseAuthorization()
                }
              @unknown default:
                result([
                  RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
                  RuntimePermissionChannelConfig.payloadKind: kind,
                  RuntimePermissionChannelConfig.payloadMessage: "iOS Location authorization returned an unknown state.",
                ])
              }
            }
          }
        @unknown default:
          result([
            RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: "iOS Location authorization returned an unknown state.",
          ])
        }
      }
      if Thread.isMainThread {
        evaluateLocationOnMain()
      } else {
        DispatchQueue.main.async(execute: evaluateLocationOnMain)
      }
    case RuntimePermissionChannelConfig.keyMotion:
      guard CMMotionActivityManager.isActivityAvailable() else {
        result([
          RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusUnsupported,
          RuntimePermissionChannelConfig.payloadKind: kind,
          RuntimePermissionChannelConfig.payloadMessage: "Motion activity hardware is unavailable on this iOS device.",
        ])
        return
      }
      switch CMMotionActivityManager.authorizationStatus() {
      case .authorized:
        result([
          RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusGranted,
          RuntimePermissionChannelConfig.payloadKind: kind,
        ])
      case .denied, .restricted:
        result([
          RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusPermanentlyDenied,
          RuntimePermissionChannelConfig.payloadKind: kind,
          RuntimePermissionChannelConfig.payloadMessage: "iOS Motion & Fitness access was denied in Settings.",
        ])
      case .notDetermined:
        let now = Date()
        permissionMotionManager.queryActivityStarting(
          from: now.addingTimeInterval(RuntimePermissionChannelConfig.motionProbeLookbackSeconds),
          to: now,
          to: .main
        ) { _, error in
          let granted = CMMotionActivityManager.authorizationStatus() == .authorized && error == nil
          result([
            RuntimePermissionChannelConfig.payloadStatus: granted
              ? RuntimePermissionChannelConfig.statusGranted
              : RuntimePermissionChannelConfig.statusDenied,
            RuntimePermissionChannelConfig.payloadKind: kind,
            RuntimePermissionChannelConfig.payloadMessage: granted
              ? nil
              : (error?.localizedDescription ?? "iOS Motion & Fitness access was denied in Settings."),
          ])
        }
      @unknown default:
        result([
          RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusDenied,
          RuntimePermissionChannelConfig.payloadKind: kind,
          RuntimePermissionChannelConfig.payloadMessage: "iOS Motion & Fitness authorization returned an unknown state.",
        ])
      }
    default:
      result([
        RuntimePermissionChannelConfig.payloadStatus: RuntimePermissionChannelConfig.statusUnsupported,
        RuntimePermissionChannelConfig.payloadKind: kind,
        RuntimePermissionChannelConfig.payloadMessage: "Unsupported iOS runtime permission key: \(iosKey)",
      ])
    }
  }

  func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
    let drainOnMain: () -> Void = { [weak self] in
      guard let self = self else { return }
      let status = manager.authorizationStatus
      guard status != .notDetermined, !self.pendingLocationPermissionCallbacks.isEmpty else {
        return
      }
      let callbacks = self.pendingLocationPermissionCallbacks
      self.pendingLocationPermissionCallbacks.removeAll()
      for callback in callbacks {
        callback(status)
      }
    }
    if Thread.isMainThread {
      drainOnMain()
    } else {
      DispatchQueue.main.async(execute: drainOnMain)
    }
  }

  private func notifyMemoryTrim(level: MemoryTrimLevel, source: MemoryTrimSource) {
    memoryLimiterChannel?.invokeMethod(
      MemoryLimiterMethod.onTrimMemory.rawValue,
      arguments: [
        MemoryLimiterPayloadKey.level: level.rawValue,
        MemoryLimiterPayloadKey.source: source.rawValue,
      ]
    )
  }
}
