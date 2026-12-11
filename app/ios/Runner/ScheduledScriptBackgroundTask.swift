import BackgroundTasks
import Flutter
import UIKit

/// BGTaskScheduler bridge that wakes the app for due scheduled scripts.
///
/// Wire contract mirrors `app/lib/src/core/platform/scheduled_script_wakeups.dart`:
/// - Dart → native `arm {storeDir, dueAtMs}` submits a `BGAppRefreshTaskRequest`
///   whose `earliestBeginDate` is the next due instant (iOS decides the real time).
/// - Dart → native `cancel` withdraws the pending request.
/// - native → Dart `fireDue` when the live engine is present; otherwise a headless
///   engine runs `scheduledScriptWakeupMain` and reports `done` / `failed` on the
///   headless channel. Either way the task is completed with the real outcome.
final class ScheduledScriptBackgroundTask: NSObject, FlutterPlugin {
  /// Must be listed under `BGTaskSchedulerPermittedIdentifiers` in Info.plist.
  static let taskIdentifier = "com.ferrislm.scheduledscripts"

  private static let channelName = "com.ferrislm.app/scheduled_script_wakeups"
  private static let headlessChannelName = "com.ferrislm.app/scheduled_script_wakeups/headless"
  private static let headlessEngineName = "ferrislm.scheduled_scripts"
  private static let storeDirDefaultsKey = "ai.ferrislm.scheduled_scripts.store_dir"
  private static let dartLibraryUri =
    "package:ferrislm_app/src/core/platform/scheduled_script_wakeups_io.dart"
  private static let dartEntrypoint = "scheduledScriptWakeupMain"
  private static let millisecondsPerSecond: Double = 1000

  private enum Method: String {
    case arm, cancel, fireDue
  }

  private enum HeadlessMethod: String {
    case done, failed
  }

  private enum Key {
    static let storeDir = "storeDir"
    static let dueAtMs = "dueAtMs"
    static let message = "message"
  }

  private enum ErrorCode: String {
    case invalidArgument = "invalid_argument"
    case bgTask = "bgtask"
  }

  /// Channel of the implicit (UI) engine while it is alive.
  private static var liveChannel: FlutterMethodChannel?
  /// Headless engine of the run in flight, kept so expiration can tear it down.
  private static var headlessEngine: FlutterEngine?

  static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: registrar.messenger())
    let instance = ScheduledScriptBackgroundTask()
    registrar.addMethodCallDelegate(instance, channel: channel)
    liveChannel = channel
  }

  /// Registers the launch handler; BGTaskScheduler requires this before launch finishes.
  static func registerLaunchHandler() {
    BGTaskScheduler.shared.register(forTaskWithIdentifier: taskIdentifier, using: nil) { task in
      guard let refresh = task as? BGAppRefreshTask else {
        task.setTaskCompleted(success: false)
        return
      }
      handle(refresh)
    }
  }

  func detachFromEngine(for registrar: FlutterPluginRegistrar) {
    Self.liveChannel = nil
  }

  // MARK: - Dart → native

  func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    guard let method = Method(rawValue: call.method) else {
      result(FlutterMethodNotImplemented)
      return
    }
    switch method {
    case .arm:
      arm(call, result)
    case .cancel:
      BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: Self.taskIdentifier)
      result(nil)
    case .fireDue:
      // Only ever sent native → Dart.
      result(FlutterMethodNotImplemented)
    }
  }

  private func arm(_ call: FlutterMethodCall, _ result: @escaping FlutterResult) {
    guard
      let args = call.arguments as? [String: Any],
      let storeDir = args[Key.storeDir] as? String, !storeDir.isEmpty,
      let dueAtMs = args[Key.dueAtMs] as? NSNumber
    else {
      result(flutterError(.invalidArgument, "arm requires non-empty storeDir and integer dueAtMs"))
      return
    }
    let request = BGAppRefreshTaskRequest(identifier: Self.taskIdentifier)
    request.earliestBeginDate = Date(
      timeIntervalSince1970: dueAtMs.doubleValue / Self.millisecondsPerSecond)
    do {
      // Replaces any pending request with the same identifier.
      try BGTaskScheduler.shared.submit(request)
    } catch {
      result(flutterError(.bgTask, "BGTaskScheduler.submit failed: \(error)"))
      return
    }
    UserDefaults.standard.set(storeDir, forKey: Self.storeDirDefaultsKey)
    result(nil)
  }

  private func flutterError(_ code: ErrorCode, _ message: String) -> FlutterError {
    FlutterError(code: code.rawValue, message: message, details: nil)
  }

  // MARK: - Task execution

  private static func handle(_ task: BGAppRefreshTask) {
    var completed = false
    let finish: (Bool) -> Void = { success in
      guard !completed else { return }
      completed = true
      task.setTaskCompleted(success: success)
    }
    task.expirationHandler = {
      NSLog("ScheduledScriptBackgroundTask: expired before scripts finished")
      headlessEngine?.destroyContext()
      headlessEngine = nil
      finish(false)
    }
    if let live = liveChannel {
      fireOnLiveEngine(live, completion: finish)
      return
    }
    guard let storeDir = UserDefaults.standard.string(forKey: storeDirDefaultsKey), !storeDir.isEmpty else {
      NSLog("ScheduledScriptBackgroundTask: no store directory recorded; cannot run headless")
      finish(false)
      return
    }
    fireHeadless(storeDir: storeDir, completion: finish)
  }

  private static func fireOnLiveEngine(
    _ channel: FlutterMethodChannel, completion: @escaping (Bool) -> Void
  ) {
    channel.invokeMethod(Method.fireDue.rawValue, arguments: nil) { reply in
      if let error = reply as? FlutterError {
        NSLog("ScheduledScriptBackgroundTask: fireDue failed \(error.code): \(error.message ?? "")")
        completion(false)
        return
      }
      if let sentinel = reply as? NSObject, sentinel === FlutterMethodNotImplemented {
        NSLog("ScheduledScriptBackgroundTask: fireDue not implemented by the Dart bridge")
        completion(false)
        return
      }
      completion(true)
    }
  }

  private static func fireHeadless(storeDir: String, completion: @escaping (Bool) -> Void) {
    let engine = FlutterEngine(name: headlessEngineName)
    headlessEngine = engine
    let headless = FlutterMethodChannel(
      name: headlessChannelName, binaryMessenger: engine.binaryMessenger)
    headless.setMethodCallHandler { call, result in
      result(nil)
      guard headlessEngine === engine else { return }
      headlessEngine = nil
      let outcome = HeadlessMethod(rawValue: call.method)
      if outcome != .done {
        let message = (call.arguments as? [String: Any])?[Key.message] as? String ?? call.method
        NSLog("ScheduledScriptBackgroundTask: headless run failed: \(message)")
      }
      engine.destroyContext()
      completion(outcome == .done)
    }
    let started = engine.run(
      withEntrypoint: dartEntrypoint,
      libraryURI: dartLibraryUri,
      initialRoute: nil,
      entrypointArgs: [storeDir])
    if !started {
      NSLog("ScheduledScriptBackgroundTask: headless engine failed to start")
      headlessEngine = nil
      engine.destroyContext()
      completion(false)
    }
  }
}
