import "../../rust/api/catalogue.dart" as rust_catalogue;
import "../../rust/api/device_bridge.dart" as rust_device_bridge;

/// Injectable Rust FFI synchronization bindings for `FlutterHostDeviceBridge` (`L139.A.5`, `L139.F.1`).
class HostDeviceRustSyncBindings {
  /// Attaches the native host device bridge to the active Rust engine.
  final Future<void> Function() attachSystemHostDeviceBridge;

  /// Synchronizes static hardware/OS/display telemetry to the Rust core.
  final Future<void> Function({
    required String osFamily,
    required String osVersion,
    int? apiLevel,
    String? systemVersion,
    required String deviceModel,
    required String manufacturer,
    required String cpuArch,
    required int cpuCores,
    int? physicalCores,
    String? gpuNpuAdapter,
    String? gpuDriverInfo,
    required int totalRamBytes,
    int? swapCeilingBytes,
    int? displayWidthPx,
    int? displayHeightPx,
    double? displayDpi,
    double? displayRefreshRateHz,
    required String locale,
    required String timezone,
    required String appVersion,
    required String appBuild,
  }) syncHostDeviceInfo;

  /// Replaces synced installed OS intent handlers in `MobileIntentRuntimeHandle`.
  final Future<void> Function({
    required List<Map<String, Object?>> handlers,
  }) syncInstalledIntentHandlers;

  /// Drains pending outbound Android intent dispatches (`start_activity`, `send_broadcast`, `start_activity_for_result`).
  final Future<List<Map<String, Object?>>> Function()
      drainPendingAndroidIntents;

  /// Completes a pending `StartActivityForResult` handle (`int_*`) in Rust.
  final Future<void> Function({
    required String intentId,
    required String resolvedHandler,
    required int resultCode,
    String? dataUri,
    Map<String, Object?> extras,
    bool tainted,
  }) completeAndroidIntentResult;

  /// Drains pending outbound Android `BroadcastReceiver` subscriptions.
  final Future<List<Map<String, Object?>>> Function()
      drainPendingBroadcastSubscriptions;

  /// Drains pending outbound AI intent replies.
  final Future<List<Map<String, Object?>>> Function()
      drainPendingAiIntentReplies;

  /// Drains pending outbound Apple Shortcut (`ios_shortcut` / macOS `shortcuts`) dispatches.
  final Future<List<Map<String, Object?>>> Function() drainPendingIosShortcuts;

  /// Drains pending outbound iOS Live Activity (`ActivityKit`) updates.
  final Future<List<Map<String, Object?>>> Function()
      drainPendingIosLiveActivities;

  /// Synchronizes battery, thermal, and network status to the Rust core.
  final Future<void> Function({
    required int batteryPercent,
    required bool isCharging,
    required String thermalState,
    required String networkType,
    required bool lowPowerMode,
    int availableRamBytes,
    int freeStorageBytes,
    bool isMetered,
  }) syncHostDeviceStatus;

  /// Synchronizes geolocation and motion state to the Rust core.
  final Future<void> Function({
    required double latitudeDeg,
    required double longitudeDeg,
    double? altitudeM,
    double? accuracyM,
    String? streetAddress,
    String? city,
    String? postalCode,
    String? country,
    String? timezone,
    String motionState,
    bool headphonesConnected,
  }) syncHostDeviceLocation;

  /// Synchronizes native calendar events to the Rust core.
  final Future<void> Function({
    required List<Map<String, Object?>> events,
  }) syncHostCalendarEvents;

  /// Synchronizes address book contacts to the Rust core.
  final Future<void> Function({
    required List<Map<String, Object?>> contacts,
  }) syncHostContacts;

  /// Synchronizes aggregated health metrics to the Rust core.
  final Future<void> Function({
    required Map<String, Object?> summary,
  }) syncHostHealthSummary;

  /// Synchronizes hardware OCR results to the Rust core.
  final Future<void> Function({
    required String pathOrUri,
    required Map<String, Object?> result,
  }) syncHostOcrResult;

  /// Drains queued calendar events created by Rust agent turns.
  final Future<List<Map<String, Object?>>> Function()
      drainCreatedCalendarEvents;

  /// Drains queued external intents launched by Rust agent turns.
  final Future<List<Map<String, Object?>>> Function()
      drainLaunchedExternalIntents;

  /// Enables or disables an OS system model in the Rust catalogue (`L139.F.1`).
  final Future<bool> Function({
    required String id,
    required bool enabled,
  }) setOsSystemModelEnabled;

  /// Parses per-turn routing override fields into a structured directive (`L139.F.1`).
  final Future<rust_catalogue.TurnRoutingDirective> Function({
    String? cloudPolicy,
    String? pinModelId,
    String? pinTier,
  }) parseTurnRoutingDirective;

  /// Pushes an external OS broadcast event into `MobileIntentRuntimeHandle` (`L139.F.1`).
  final Future<int> Function({
    required String action,
    String? senderPackage,
    String? dataUri,
    Map<String, Object?> extras,
  }) pushOsBroadcastEvent;

  /// Pushes an inbound AI Intent into `MobileIntentRuntimeHandle` (`L139.F.1`).
  final Future<rust_device_bridge.AiIntentEnvelope> Function({
    required rust_device_bridge.AiIntentKind kind,
    String? nativeIntentId,
    String? sourcePackage,
    String? instruction,
    String? selectedText,
    List<String> sharedUris,
    Map<String, Object?> extras,
    bool expectsReply,
  }) pushInboundAiIntent;

  /// Updates the cached OS local model availability reported by the platform bridge.
  final Future<void> Function({
    required rust_device_bridge.OsModelAvailability availability,
  }) syncOsLocalModelAvailability;

  /// Probes the current OS local model availability from the Rust bridge.
  final Future<rust_device_bridge.OsModelAvailability> Function()
      probeOsLocalModelAvailability;

  /// Submits a pre-computed teacher completion from the OS local model runtime.
  final Future<void> Function({
    required rust_device_bridge.OsTeacherCompletion completion,
  }) submitOsLocalModelCompletion;

  /// Clears all queued OS local model completions in the Rust device bridge.
  final Future<void> Function() clearOsLocalModelCompletions;

  /// Creates custom [HostDeviceRustSyncBindings] for testing or custom runtimes.
  const HostDeviceRustSyncBindings({
    required this.attachSystemHostDeviceBridge,
    this.syncHostDeviceInfo = rust_device_bridge.syncHostDeviceInfo,
    this.syncInstalledIntentHandlers =
        rust_device_bridge.syncInstalledIntentHandlers,
    this.drainPendingAndroidIntents =
        rust_device_bridge.drainPendingAndroidIntents,
    this.completeAndroidIntentResult =
        rust_device_bridge.completeAndroidIntentResult,
    this.drainPendingBroadcastSubscriptions =
        rust_device_bridge.drainPendingBroadcastSubscriptions,
    this.drainPendingAiIntentReplies =
        rust_device_bridge.drainPendingAiIntentReplies,
    this.drainPendingIosShortcuts = rust_device_bridge.drainPendingIosShortcuts,
    this.drainPendingIosLiveActivities =
        rust_device_bridge.drainPendingIosLiveActivities,
    required this.syncHostDeviceStatus,
    required this.syncHostDeviceLocation,
    required this.syncHostCalendarEvents,
    required this.syncHostContacts,
    required this.syncHostHealthSummary,
    required this.syncHostOcrResult,
    required this.drainCreatedCalendarEvents,
    required this.drainLaunchedExternalIntents,
    this.setOsSystemModelEnabled = rust_catalogue.setOsSystemModelEnabled,
    this.parseTurnRoutingDirective = rust_catalogue.parseTurnRoutingDirective,
    this.pushOsBroadcastEvent = rust_device_bridge.pushOsBroadcastEvent,
    this.pushInboundAiIntent = rust_device_bridge.pushInboundAiIntent,
    this.syncOsLocalModelAvailability =
        rust_device_bridge.syncOsLocalModelAvailability,
    this.probeOsLocalModelAvailability =
        rust_device_bridge.probeOsLocalModelAvailability,
    this.submitOsLocalModelCompletion =
        rust_device_bridge.submitOsLocalModelCompletion,
    this.clearOsLocalModelCompletions =
        rust_device_bridge.clearOsLocalModelCompletions,
  });

  /// Default production FFI bindings backed by `package:ferrislm_app/src/rust/api/device_bridge.dart`
  /// and `package:ferrislm_app/src/rust/api/catalogue.dart`.
  const HostDeviceRustSyncBindings.defaultFfi()
      : attachSystemHostDeviceBridge =
            rust_device_bridge.attachSystemHostDeviceBridge,
        syncHostDeviceInfo = rust_device_bridge.syncHostDeviceInfo,
        syncInstalledIntentHandlers =
            rust_device_bridge.syncInstalledIntentHandlers,
        drainPendingAndroidIntents =
            rust_device_bridge.drainPendingAndroidIntents,
        completeAndroidIntentResult =
            rust_device_bridge.completeAndroidIntentResult,
        drainPendingBroadcastSubscriptions =
            rust_device_bridge.drainPendingBroadcastSubscriptions,
        drainPendingAiIntentReplies =
            rust_device_bridge.drainPendingAiIntentReplies,
        drainPendingIosShortcuts = rust_device_bridge.drainPendingIosShortcuts,
        drainPendingIosLiveActivities =
            rust_device_bridge.drainPendingIosLiveActivities,
        syncHostDeviceStatus = rust_device_bridge.syncHostDeviceStatus,
        syncHostDeviceLocation = rust_device_bridge.syncHostDeviceLocation,
        syncHostCalendarEvents = rust_device_bridge.syncHostCalendarEvents,
        syncHostContacts = rust_device_bridge.syncHostContacts,
        syncHostHealthSummary = rust_device_bridge.syncHostHealthSummary,
        syncHostOcrResult = rust_device_bridge.syncHostOcrResult,
        drainCreatedCalendarEvents =
            rust_device_bridge.drainCreatedCalendarEvents,
        drainLaunchedExternalIntents =
            rust_device_bridge.drainLaunchedExternalIntents,
        setOsSystemModelEnabled = rust_catalogue.setOsSystemModelEnabled,
        parseTurnRoutingDirective = rust_catalogue.parseTurnRoutingDirective,
        pushOsBroadcastEvent = rust_device_bridge.pushOsBroadcastEvent,
        pushInboundAiIntent = rust_device_bridge.pushInboundAiIntent,
        syncOsLocalModelAvailability =
            rust_device_bridge.syncOsLocalModelAvailability,
        probeOsLocalModelAvailability =
            rust_device_bridge.probeOsLocalModelAvailability,
        submitOsLocalModelCompletion =
            rust_device_bridge.submitOsLocalModelCompletion,
        clearOsLocalModelCompletions =
            rust_device_bridge.clearOsLocalModelCompletions;
}
