import 'dart:async' show unawaited;
import 'dart:convert';

import 'package:flutter/foundation.dart'
    show TargetPlatform, debugPrint, defaultTargetPlatform, kIsWeb;

import '../../rust/api/device_bridge.dart' as rust_device_bridge;
import 'host_device_models.dart';
import 'host_device_rust_sync_bindings.dart';
import 'host_device_telemetry_wire.dart';

export 'host_device_telemetry_wire.dart';

/// Decoded representation of an external intent queued by Rust for host execution.
class DrainedHostExternalIntent {
  /// Target intent URI (e.g. `mailto:`, `https://`, `maps:`).
  final String targetUri;

  /// Intent kind classification.
  final String? kind;

  /// Subject or display title.
  final String? title;

  /// Body or extra payload text.
  final String? body;

  /// Creates a [DrainedHostExternalIntent].
  const DrainedHostExternalIntent({
    required this.targetUri,
    this.kind,
    this.title,
    this.body,
  });
}

/// Abstract host device service operations required by [HostDeviceTelemetrySyncCoordinator].
abstract class HostDeviceOperationsConsumer {
  /// Queries real-time battery, thermal, and network status.
  Future<HostBridgeResult<HostDeviceStatus>> getDeviceStatus();

  /// Queries current device geolocation.
  Future<HostBridgeResult<HostGeoCoordinates>> getLocation({
    bool coarse = false,
  });

  /// Lists calendar events overlapping `[startIso, endIso]`.
  Future<HostBridgeResult<List<HostCalendarEvent>>> listCalendarEvents({
    required String startIso,
    required String endIso,
  });

  /// Searches contacts address book.
  Future<HostBridgeResult<List<HostContactEntry>>> searchContacts(String query);

  /// Queries aggregated daily health metrics.
  Future<HostBridgeResult<HostHealthSummary>> queryHealthSummary({
    required String startIso,
    required String endIso,
  });

  /// Creates a confirmed calendar event on the native host.
  Future<HostBridgeResult<HostCalendarEvent>> createCalendarEvent(
    HostCalendarEvent draftEvent,
  );

  /// Launches an external OS app intent.
  Future<HostBridgeResult<bool>> launchExternalIntent({
    required String targetUri,
    String? kind,
    String? title,
    String? body,
  });
}

/// Extended host device consumer supporting OS local NPU model probing and streaming (`L166.B.1`).
abstract class HostDeviceOsModelOperationsConsumer
    extends HostDeviceOperationsConsumer {
  /// Registers the platform `MethodChannel` handler for `onOsModelStreamDelta`,
  /// `onOsModelStreamComplete`, and `onOsModelStreamError`.
  void ensureOsModelStreamMethodCallHandlerRegistered();

  /// Probes `"os_local_model_availability"` on the native host bridge `MethodChannel`.
  Future<HostBridgeResult<rust_device_bridge.OsModelAvailability>>
      queryNativeOsLocalModelAvailability();

  /// Forwards a pending `OsSystemChatRequest` payload to `"os_local_model_stream"` on the `MethodChannel`.
  Future<HostBridgeResult<Map<String, Object?>>> startNativeOsLocalModelStream(
    Map<String, Object?> requestPayload,
  );
}

/// Extended host device consumer exposing hardware `device_info` and native OS intent/broadcast IPC.
abstract class HostDevicePlatformIntentsConsumer
    extends HostDeviceOperationsConsumer {
  /// Queries hardware, OS, display, and app telemetry (`device_info`).
  Future<HostBridgeResult<HostDeviceInfo>> getDeviceInfo();

  /// Dispatches an Android Intent or `PackageManager` query (`android_intent`).
  Future<HostBridgeResult<Map<Object?, Object?>>> dispatchAndroidIntent({
    required String action,
    String mode = HostTelemetryDefaults.defaultAndroidIntentMode,
    String? intentId,
    String? packageName,
    String? componentName,
    String? dataUri,
    String? mimeType,
    List<String> categories = const <String>[],
    Map<String, Object?> extras = const <String, Object?>{},
  });

  /// Dynamically subscribes to Android `BroadcastReceiver` actions (`android_broadcast_subscribe`).
  Future<HostBridgeResult<Map<Object?, Object?>>> subscribeAndroidBroadcasts({
    required List<String> actions,
    int minIntervalMs = HostTelemetryDefaults.defaultBroadcastMinIntervalMs,
  });

  /// Invokes an Apple Shortcut on iOS or macOS (`ios_shortcut`).
  Future<HostBridgeResult<Map<Object?, Object?>>> invokeIosShortcut({
    required String name,
    String? intentId,
    Map<String, Object?> input = const <String, Object?>{},
  }) async =>
      const HostBridgeUnavailable<Map<Object?, Object?>>(
        HostBridgeUnavailableReason.missingPlugin,
        method: HostTelemetryMethods.iosShortcut,
      );

  /// Updates an iOS Lock Screen / Dynamic Island Live Activity (`ios_live_activity`).
  Future<HostBridgeResult<Map<Object?, Object?>>> updateIosLiveActivity({
    required String activityId,
    required String operation,
    required String title,
    String? subtitle,
    double? progress,
    String? badgeText,
  }) async =>
      const HostBridgeUnavailable<Map<Object?, Object?>>(
        HostBridgeUnavailableReason.missingPlugin,
        method: HostTelemetryMethods.iosLiveActivity,
      );

  /// Polls buffered Android broadcast events and inbound OS AI Intents (`mobile_events_poll`).
  Future<HostBridgeResult<Map<Object?, Object?>>> pollMobileEvents({
    bool drain = true,
    bool drainShareOnly = false,
    bool excludeShareSheet = false,
  });

  /// Replies to an inbound Android `ACTION_PROCESS_TEXT` or AI Intent (`ai_intent_reply`).
  Future<HostBridgeResult<Map<Object?, Object?>>> replyAiIntent({
    required String intentId,
    String? replacementText,
  });
}

/// Extended host device operations consumer supporting `contacts_create`, broadcast categories,
/// and `ai_intent_reply` `expects_reply`/`result_extras` without breaking minimal test fakes.
abstract class HostDeviceExtendedOperationsConsumer
    implements HostDevicePlatformIntentsConsumer {
  /// Creates a contact in the native OS address book (`contacts_create`).
  Future<HostBridgeResult<HostContactEntry>> createContact({
    required String displayName,
    String? phone,
    String? email,
    String? organization,
    String? note,
  });

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> subscribeAndroidBroadcasts({
    required List<String> actions,
    List<String> categories = const <String>[],
    int minIntervalMs = HostTelemetryDefaults.defaultBroadcastMinIntervalMs,
  });

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> replyAiIntent({
    required String intentId,
    String? replacementText,
    bool expectsReply = false,
    Map<String, Object?> resultExtras = const <String, Object?>{},
  });
}

extension _TelemetryMapLookup on Map<Object?, Object?> {
  String? trimmed(String key) {
    final String value =
        (this[key] ?? HostTelemetryDefaults.emptyText).toString().trim();
    return value.isEmpty ? null : value;
  }

  String trimmedOrEmpty(String key) =>
      (this[key] ?? HostTelemetryDefaults.emptyText).toString().trim();

  String? rawString(String key) => this[key]?.toString();

  int intOr(String key, int fallback) =>
      (this[key] as num?)?.toInt() ?? fallback;

  bool isTrue(String key) => this[key] == true;

  List<String> stringList(String key, {bool skipEmpty = false}) {
    final Iterable<String> values =
        (this[key] as List<dynamic>? ?? const <dynamic>[])
            .map((Object? item) => item.toString());
    return (skipEmpty
            ? values.where((String value) => value.isNotEmpty)
            : values)
        .toList(growable: false);
  }

  HostIntentDispatchStatus? dispatchStatus() {
    final String? raw = trimmed(HostTelemetryKeys.status);
    return raw == null ? null : HostIntentDispatchStatus.tryFromWire(raw);
  }

  Map<String, Object?> extrasMap(String key) {
    final Object? raw = this[key];
    if (raw is! Map<Object?, Object?>) {
      return const <String, Object?>{};
    }
    final Map<String, Object?> out = <String, Object?>{};
    for (final MapEntry<Object?, Object?> entry in raw.entries) {
      final String k =
          (entry.key ?? HostTelemetryDefaults.emptyText).toString();
      final Object? val = entry.value;
      if (k.isEmpty || val == null) {
        continue;
      }
      if (val is bool || val is int || val is double || val is String) {
        out[k] = val;
      } else if (val is List<Object?>) {
        out[k] = val
            .where((Object? item) => item != null)
            .map((Object? item) => item.toString())
            .toList(growable: false);
      }
    }
    return out;
  }
}

/// Coordinates bidirectional telemetry synchronization and queue draining between
/// the native host device platform and the Rust `SystemHostDeviceBridge` (`L139.A.5`, `L166.B.1`, `L168.A.2`).
class HostDeviceTelemetrySyncCoordinator {
  /// Rust FFI synchronization bindings.
  final HostDeviceRustSyncBindings _rustSyncBindings;

  /// Optional custom callback for polling pending OS model requests from Rust.
  final Future<List<Map<String, Object?>>> Function()?
      _customPollPendingOsModelRequests;

  /// Optional custom callback for ingesting an OS model stream event into Rust.
  final Future<bool> Function(Map<String, Object?> event)?
      _customIngestOsModelStreamEvent;

  /// Optional override forcing Android-only intent/broadcast probing & draining.
  final bool? _isAndroidHostOverride;

  /// Optional override forcing mobile (`Android` / `iOS`) event polling & AI intent replies.
  final bool? _isMobileHostOverride;

  /// Optional override forcing Apple (`iOS` / `macOS`) Shortcut & Live Activity draining.
  final bool? _isAppleHostOverride;

  static final Set<Object> _missingMobileEventsBridges = Set<Object>.identity();
  static final Set<String> _inFlightOsModelRequestIds = <String>{};

  /// Creates a [HostDeviceTelemetrySyncCoordinator] using the given bindings.
  const HostDeviceTelemetrySyncCoordinator({
    required HostDeviceRustSyncBindings rustSyncBindings,
    Future<List<Map<String, Object?>>> Function()? pollPendingOsModelRequests,
    Future<bool> Function(Map<String, Object?> event)? ingestOsModelStreamEvent,
    bool? isAndroidHost,
    bool? isMobileHost,
    bool? isAppleHost,
  })  : _rustSyncBindings = rustSyncBindings,
        _customPollPendingOsModelRequests = pollPendingOsModelRequests,
        _customIngestOsModelStreamEvent = ingestOsModelStreamEvent,
        _isAndroidHostOverride = isAndroidHost,
        _isMobileHostOverride = isMobileHost,
        _isAppleHostOverride = isAppleHost;

  bool get _isAndroidHost =>
      _isAndroidHostOverride ??
      (!kIsWeb && defaultTargetPlatform == TargetPlatform.android);

  bool get _isMobileHost =>
      _isMobileHostOverride ??
      (!kIsWeb &&
          (defaultTargetPlatform == TargetPlatform.android ||
              defaultTargetPlatform == TargetPlatform.iOS));

  bool get _isAppleHost {
    if (_isAppleHostOverride != null) {
      return _isAppleHostOverride;
    }
    if (_isAndroidHostOverride != null || _isMobileHostOverride != null) {
      return !_isAndroidHost && _isMobileHost;
    }
    return !kIsWeb &&
        (defaultTargetPlatform == TargetPlatform.iOS ||
            defaultTargetPlatform == TargetPlatform.macOS);
  }

  bool get _isIosHost => _isAppleHost && _isMobileHost;

  bool get _hasDeviceInfoPlugin {
    if (_isAndroidHostOverride != null ||
        _isMobileHostOverride != null ||
        _isAppleHostOverride != null) {
      return _isAndroidHost || _isMobileHost || _isAppleHost;
    }
    return !kIsWeb &&
        (defaultTargetPlatform == TargetPlatform.android ||
            defaultTargetPlatform == TargetPlatform.iOS ||
            defaultTargetPlatform == TargetPlatform.macOS);
  }

  static void _logSyncFailure(
    HostTelemetrySyncStage stage,
    Object err,
    StackTrace st,
  ) =>
      debugPrint(HostTelemetryDefaults.syncFailedLog(stage, err, st));

  /// Polls all pending `OsSystemChatRequest`s from `global_os_system_runtime_registry` over FFI (`L166.B.1`, `L168.A.2`).
  Future<List<Map<String, Object?>>> pollPendingOsModelRequests() {
    final Future<List<Map<String, Object?>>> Function()? custom =
        _customPollPendingOsModelRequests;
    if (custom != null) {
      return custom();
    }
    return rust_device_bridge.pollPendingOsModelRequests();
  }

  /// Forwards a streaming event (`delta`, `complete`, or `error`) from `HostDeviceBridgePlugin`
  /// into `global_os_system_runtime_registry` via `ingest_os_model_stream_event` (`L166.B.1`, `L168.A.2`).
  Future<bool> ingestOsModelStreamEvent(Map<String, Object?> event) {
    final Future<bool> Function(Map<String, Object?> event)? custom =
        _customIngestOsModelStreamEvent;
    if (custom != null) {
      return custom(event);
    }
    return rust_device_bridge.ingestOsModelStreamEvent(event);
  }

  /// Converts a [HostCalendarEvent] into the wire map expected by Rust `SystemHostDeviceBridge`.
  static Map<String, Object?> buildWireCalendarEvent(HostCalendarEvent event) {
    return <String, Object?>{
      HostTelemetryKeys.eventId: event.id,
      HostCalendarEvent.titleKey: event.title,
      HostTelemetryKeys.startTimeIso: event.startIso,
      HostTelemetryKeys.endTimeIso: event.endIso,
      HostCalendarEvent.locationKey: event.location,
      HostCalendarEvent.attendeesKey: event.attendees,
      HostCalendarEvent.notesKey: event.notes,
      if (event.reminderMinutes != null)
        HostCalendarEvent.reminderMinutesKey: event.reminderMinutes,
    };
  }

  /// Converts a [HostContactEntry] into the wire map expected by Rust `SystemHostDeviceBridge`.
  static Map<String, Object?> buildWireContactEntry(
    HostContactEntry contact,
    int index,
  ) {
    final String contactId =
        (contact.id != null && contact.id!.trim().isNotEmpty)
            ? contact.id!.trim()
            : HostTelemetryDefaults.fallbackContactId(index);
    return <String, Object?>{
      HostContactEntry.contactIdKey: contactId,
      HostContactEntry.displayNameKey: contact.displayName,
      HostContactEntry.emailsKey: contact.emails,
      HostContactEntry.phonesKey: contact.phoneNumbers,
      HostContactEntry.organizationKey: contact.organization,
      if (contact.notes != null) HostContactEntry.notesKey: contact.notes,
      HostContactEntry.birthdayKey: contact.birthday,
    };
  }

  /// Converts a [HostHealthSummary] into the wire map expected by Rust `SystemHostDeviceBridge`.
  static Map<String, Object?> buildWireHealthSummary(HostHealthSummary health) {
    return <String, Object?>{
      HostHealthSummary.totalStepsKey: health.steps,
      HostHealthSummary.averageSleepHoursKey: health.sleepDurationHours,
      HostHealthSummary.restingHeartRateBpmKey: health.restingHeartRateBpm,
      HostHealthSummary.workoutSessionsKey: health.workoutSessions,
    };
  }

  /// Parses a raw drained calendar map from Rust into a strongly typed [HostCalendarEvent].
  static HostCalendarEvent parseDrainedCalendarEvent(
    Map<String, Object?> rawEvent, {
    required String defaultStartIso,
    required String defaultEndIso,
  }) {
    return HostCalendarEvent(
      id: (rawEvent[HostTelemetryKeys.eventId] ??
              rawEvent[HostCalendarEvent.idKey] ??
              HostTelemetryDefaults.pendingCalendarEventId)
          .toString(),
      title: (rawEvent[HostCalendarEvent.titleKey] ??
              HostTelemetryDefaults.untitledCalendarEventTitle)
          .toString(),
      startIso: (rawEvent[HostTelemetryKeys.startTimeIso] ??
              rawEvent[HostCalendarEvent.startIsoKey] ??
              defaultStartIso)
          .toString(),
      endIso: (rawEvent[HostTelemetryKeys.endTimeIso] ??
              rawEvent[HostCalendarEvent.endIsoKey] ??
              defaultEndIso)
          .toString(),
      location: rawEvent[HostCalendarEvent.locationKey] as String?,
      attendees: rawEvent.stringList(HostCalendarEvent.attendeesKey),
      notes: rawEvent[HostCalendarEvent.notesKey] as String? ??
          rawEvent[HostCalendarEvent.descriptionKey] as String?,
      reminderMinutes:
          (rawEvent[HostCalendarEvent.reminderMinutesKey] as num?)?.toInt(),
    );
  }

  /// Parses a raw drained intent map from Rust into a strongly typed [DrainedHostExternalIntent].
  static DrainedHostExternalIntent? parseDrainedIntent(
    Map<String, Object?> rawIntent,
  ) {
    final String targetUri = (rawIntent[HostTelemetryKeys.targetUri] ??
            rawIntent[HostTelemetryKeys.uri] ??
            HostTelemetryDefaults.emptyText)
        .toString();
    if (targetUri.isEmpty) {
      return null;
    }
    return DrainedHostExternalIntent(
      targetUri: targetUri,
      kind: rawIntent.rawString(HostTelemetryKeys.kind),
      title: rawIntent[HostCalendarEvent.titleKey] as String?,
      body: rawIntent[HostTelemetryKeys.body] as String?,
    );
  }

  /// Executes bidirectional synchronization between the native platform and Rust core.
  Future<void> syncNativeTelemetry({
    required HostDeviceOperationsConsumer bridge,
    String? calendarStartIso,
    String? calendarEndIso,
    String contactsQuery = HostTelemetryDefaults.emptyText,
    String? healthStartIso,
    String? healthEndIso,
  }) async {
    await _rustSyncBindings.attachSystemHostDeviceBridge();

    if (bridge is HostDeviceOsModelOperationsConsumer) {
      try {
        bridge.ensureOsModelStreamMethodCallHandlerRegistered();
        final HostBridgeResult<rust_device_bridge.OsModelAvailability>
            osAvailRes = await bridge.queryNativeOsLocalModelAvailability();
        if (osAvailRes
            is HostBridgeValue<rust_device_bridge.OsModelAvailability>) {
          await _rustSyncBindings.syncOsLocalModelAvailability(
            availability: osAvailRes.value,
          );
        }
      } catch (err) {
        debugPrint(HostTelemetryDefaults.osModelSyncSkippedLog(err));
      }
    }

    if (bridge is HostDevicePlatformIntentsConsumer) {
      try {
        await _syncDeviceInfoAndIntentHandlers(bridge);
      } catch (err, st) {
        _logSyncFailure(
          HostTelemetrySyncStage.deviceInfoAndIntentHandlers,
          err,
          st,
        );
      }
    }

    try {
      await _syncDeviceStatusSnapshot(bridge);
    } catch (err, st) {
      _logSyncFailure(HostTelemetrySyncStage.deviceStatus, err, st);
    }

    try {
      final HostBridgeResult<HostGeoCoordinates> locRes =
          await bridge.getLocation(coarse: true);
      if (locRes is HostBridgeValue<HostGeoCoordinates>) {
        final HostGeoCoordinates loc = locRes.value;
        await _rustSyncBindings.syncHostDeviceLocation(
          latitudeDeg: loc.latitude,
          longitudeDeg: loc.longitude,
          altitudeM: loc.altitudeMeters,
          accuracyM: loc.accuracyMeters,
          streetAddress: loc.streetAddress,
          city: loc.city ?? loc.locality,
          country: loc.country,
          timezone: loc.timezone,
          motionState:
              loc.motionState ?? HostTelemetryMotionState.stationary.wireName,
          headphonesConnected: loc.headphonesConnected ?? false,
        );
      }
    } catch (err, st) {
      _logSyncFailure(HostTelemetrySyncStage.deviceLocation, err, st);
    }

    final DateTime nowUtc = DateTime.now().toUtc();
    final String startIso = calendarStartIso ??
        nowUtc
            .subtract(HostTelemetryDefaults.calendarLookbackWindow)
            .toIso8601String();
    final String endIso = calendarEndIso ??
        nowUtc
            .add(HostTelemetryDefaults.calendarLookaheadWindow)
            .toIso8601String();

    try {
      final HostBridgeResult<List<HostCalendarEvent>> calRes =
          await bridge.listCalendarEvents(startIso: startIso, endIso: endIso);
      if (calRes is HostBridgeValue<List<HostCalendarEvent>>) {
        final List<Map<String, Object?>> wireEvents =
            calRes.value.map(buildWireCalendarEvent).toList(growable: false);
        await _rustSyncBindings.syncHostCalendarEvents(events: wireEvents);
      }
    } catch (err, st) {
      _logSyncFailure(HostTelemetrySyncStage.calendar, err, st);
    }

    try {
      final HostBridgeResult<List<HostContactEntry>> contactsRes =
          await bridge.searchContacts(contactsQuery);
      if (contactsRes is HostBridgeValue<List<HostContactEntry>>) {
        int idx = 0;
        final List<Map<String, Object?>> wireContacts = contactsRes.value
            .map((HostContactEntry c) => buildWireContactEntry(c, ++idx))
            .toList(growable: false);
        await _rustSyncBindings.syncHostContacts(contacts: wireContacts);
      }
    } catch (err, st) {
      _logSyncFailure(HostTelemetrySyncStage.contacts, err, st);
    }

    final String hStart = healthStartIso ?? startIso;
    final String hEnd = healthEndIso ?? endIso;
    try {
      final HostBridgeResult<HostHealthSummary> healthRes =
          await bridge.queryHealthSummary(startIso: hStart, endIso: hEnd);
      if (healthRes is HostBridgeValue<HostHealthSummary>) {
        await _rustSyncBindings.syncHostHealthSummary(
          summary: buildWireHealthSummary(healthRes.value),
        );
      }
    } catch (err, st) {
      _logSyncFailure(HostTelemetrySyncStage.healthSummary, err, st);
    }

    await _drainRustSideEffects(
      bridge: bridge,
      defaultStartIso: startIso,
      defaultEndIso: endIso,
    );
  }

  /// Drains pending Rust-queued device/intent actions, polls native OS broadcasts/AI intents,
  /// and optionally refreshes the live `device_status` snapshot.
  Future<void> drainSideEffectsAndPollEvents({
    required HostDeviceOperationsConsumer bridge,
    bool refreshDeviceStatus = false,
  }) async {
    if (refreshDeviceStatus) {
      await _syncDeviceStatusSnapshot(bridge);
    }
    final DateTime nowUtc = DateTime.now().toUtc();
    await _drainRustSideEffects(
      bridge: bridge,
      defaultStartIso: nowUtc.toIso8601String(),
      defaultEndIso: nowUtc
          .add(HostTelemetryDefaults.drainCalendarWindow)
          .toIso8601String(),
    );
  }

  Future<void> _syncDeviceStatusSnapshot(
    HostDeviceOperationsConsumer bridge,
  ) async {
    final HostBridgeResult<HostDeviceStatus> statusRes =
        await bridge.getDeviceStatus();
    if (statusRes is HostBridgeValue<HostDeviceStatus>) {
      final HostDeviceStatus s = statusRes.value;
      await _rustSyncBindings.syncHostDeviceStatus(
        batteryPercent: s.batteryLevelPercent,
        isCharging: s.isCharging,
        thermalState:
            s.thermalState ?? HostTelemetryThermalState.nominal.wireName,
        networkType: s.networkType,
        lowPowerMode: s.isLowPowerMode,
        availableRamBytes:
            s.availableRamBytes ?? HostTelemetryDefaults.zeroBytes,
        freeStorageBytes: s.freeStorageBytes,
        isMetered: s.isMeteredConnection,
      );
    }
  }

  Future<void> _syncDeviceInfoAndIntentHandlers(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    if (!_hasDeviceInfoPlugin) {
      return;
    }
    final HostBridgeResult<HostDeviceInfo> infoRes =
        await bridge.getDeviceInfo();
    if (infoRes is HostBridgeValue<HostDeviceInfo>) {
      final HostDeviceInfo info = infoRes.value;
      await _rustSyncBindings.syncHostDeviceInfo(
        osFamily: info.osFamily,
        osVersion: info.osVersion,
        apiLevel: info.apiLevel,
        systemVersion: info.systemVersion,
        deviceModel: info.deviceModel,
        manufacturer: info.manufacturer,
        cpuArch: info.cpuArch,
        cpuCores: info.cpuCores,
        physicalCores: info.physicalCores,
        gpuNpuAdapter: info.gpuNpuAdapter,
        gpuDriverInfo: info.gpuDriverInfo,
        totalRamBytes: info.totalRamBytes,
        swapCeilingBytes: info.swapCeilingBytes,
        displayWidthPx: info.displayWidthPx,
        displayHeightPx: info.displayHeightPx,
        displayDpi: info.displayDpi,
        displayRefreshRateHz: info.displayRefreshRateHz,
        locale: info.locale,
        timezone: info.timezone,
        appVersion: info.appVersion,
        appBuild: info.appBuildNumber,
      );
    }

    if (!_isAndroidHost) {
      return;
    }

    final Map<String, Map<String, Object?>> mergedByKey =
        <String, Map<String, Object?>>{};
    final Map<String, Set<String>> actionsByKey = <String, Set<String>>{};
    for (final HostAndroidIntentProbe probe
        in HostAndroidIntentProbe.defaultProbes) {
      final String probeAction = probe.action.wireName;
      final HostBridgeResult<Map<Object?, Object?>> res =
          await bridge.dispatchAndroidIntent(
        mode: HostAndroidIntentDispatchMode.queryHandlers.wireName,
        action: probeAction,
        dataUri: probe.dataUri,
        mimeType: probe.mimeType,
      );
      if (res is! HostBridgeValue<Map<Object?, Object?>>) {
        continue;
      }
      final Object? rawHandlers = res.value[HostTelemetryKeys.handlers];
      if (rawHandlers is! List<Object?>) {
        continue;
      }
      for (final Object? item in rawHandlers) {
        if (item is! Map<Object?, Object?>) {
          continue;
        }
        final String pkg = item.trimmedOrEmpty(HostTelemetryKeys.packageName);
        final String comp =
            item.trimmedOrEmpty(HostTelemetryKeys.componentName);
        if (pkg.isEmpty) {
          continue;
        }
        final String key = HostTelemetryDefaults.handlerCompositeKey(pkg, comp);
        final Set<String> actionSet =
            actionsByKey.putIfAbsent(key, () => <String>{});
        actionSet.add(probeAction);
        final Object? rawActions = item[HostTelemetryKeys.supportedActions];
        if (rawActions is List<Object?>) {
          for (final Object? a in rawActions) {
            final String s =
                a?.toString().trim() ?? HostTelemetryDefaults.emptyText;
            if (s.isNotEmpty) {
              actionSet.add(s);
            }
          }
        }
        mergedByKey.putIfAbsent(
          key,
          () => <String, Object?>{
            HostTelemetryKeys.packageName: pkg,
            HostTelemetryKeys.componentName: comp.isEmpty
                ? HostTelemetryDefaults.fallbackComponentName(pkg)
                : comp,
            HostTelemetryKeys.label:
                (item[HostTelemetryKeys.label] ?? pkg).toString(),
            HostTelemetryKeys.supportedActions: const <String>[],
            HostTelemetryKeys.exported: item.isTrue(HostTelemetryKeys.exported),
          },
        );
      }
    }
    if (mergedByKey.isNotEmpty) {
      final List<Map<String, Object?>> handlers = <Map<String, Object?>>[];
      for (final MapEntry<String, Map<String, Object?>> entry
          in mergedByKey.entries) {
        final List<String> sortedActions = actionsByKey[entry.key]!.toList()
          ..sort();
        handlers.add(<String, Object?>{
          ...entry.value,
          HostTelemetryKeys.supportedActions: sortedActions,
        });
      }
      await _rustSyncBindings.syncInstalledIntentHandlers(handlers: handlers);
    }
  }

  Future<void> _drainRustSideEffects({
    required HostDeviceOperationsConsumer bridge,
    required String defaultStartIso,
    required String defaultEndIso,
  }) async {
    final List<Map<String, Object?>> drainedEvents =
        await _rustSyncBindings.drainCreatedCalendarEvents();
    for (final Map<String, Object?> rawEvent in drainedEvents) {
      final HostCalendarEvent event = parseDrainedCalendarEvent(
        rawEvent,
        defaultStartIso: defaultStartIso,
        defaultEndIso: defaultEndIso,
      );
      await bridge.createCalendarEvent(event);
    }

    final List<Map<String, Object?>> drainedIntents =
        await _rustSyncBindings.drainLaunchedExternalIntents();
    for (final Map<String, Object?> rawIntent in drainedIntents) {
      if (await _tryHandleContactsCreateIntent(bridge, rawIntent)) {
        continue;
      }
      final DrainedHostExternalIntent? intent = parseDrainedIntent(rawIntent);
      if (intent != null) {
        await bridge.launchExternalIntent(
          targetUri: intent.targetUri,
          kind: intent.kind,
          title: intent.title,
          body: intent.body,
        );
      }
    }

    if (bridge is HostDevicePlatformIntentsConsumer) {
      await _drainPlatformIntentAndBroadcastQueues(bridge);
    }

    if (bridge is HostDeviceOsModelOperationsConsumer) {
      await dispatchPendingOsModelRequests(bridge);
    }
  }

  /// Claims and launches any pending OS local model requests (`Apple FoundationModels`,
  /// `Android AICore`) without blocking the caller or re-dispatching in-flight streams.
  Future<int> dispatchPendingOsModelRequests(
    HostDeviceOsModelOperationsConsumer bridge,
  ) async {
    final List<Map<String, Object?>> pendingOsRequests =
        await pollPendingOsModelRequests();
    int launched = 0;
    for (final Map<String, Object?> req in pendingOsRequests) {
      final String reqId =
          (req['request_id'] ?? req['prompt_id'] ?? '').toString().trim();
      if (reqId.isEmpty || !_inFlightOsModelRequestIds.add(reqId)) {
        continue;
      }
      launched += 1;
      unawaited(_runNativeOsLocalModelStream(bridge, req, reqId));
    }
    return launched;
  }

  Future<void> _runNativeOsLocalModelStream(
    HostDeviceOsModelOperationsConsumer bridge,
    Map<String, Object?> req,
    String reqId,
  ) async {
    try {
      final HostBridgeResult<Map<String, Object?>> res =
          await bridge.startNativeOsLocalModelStream(req);
      if (res is HostBridgeUnavailable<Map<String, Object?>>) {
        final String detail =
            'OS local model stream unavailable (${res.method}: ${res.reason.description})';
        await ingestOsModelStreamEvent(<String, Object?>{
          'event': 'error',
          'request_id': reqId,
          'message': detail,
        });
      } else if (res is HostBridgeValue<Map<String, Object?>>) {
        final String completion =
            (res.value['completion_text'] ?? res.value['final_text'] ?? '')
                .toString();
        if (completion.isNotEmpty) {
          // Idempotent safety net if native returned synchronously without emitting onOsModelStreamComplete.
          await ingestOsModelStreamEvent(<String, Object?>{
            'event': 'complete',
            'request_id': reqId,
            'final_text': completion,
          });
        }
      }
    } catch (err) {
      await ingestOsModelStreamEvent(<String, Object?>{
        'event': 'error',
        'request_id': reqId,
        'message': err.toString(),
      });
    } finally {
      _inFlightOsModelRequestIds.remove(reqId);
    }
  }

  Future<bool> _tryHandleContactsCreateIntent(
    HostDeviceOperationsConsumer bridge,
    Map<String, Object?> rawIntent,
  ) async {
    final String targetUriRaw = (rawIntent[HostTelemetryKeys.targetUri] ??
            rawIntent[HostTelemetryKeys.uri] ??
            HostTelemetryDefaults.emptyText)
        .toString()
        .trim();
    final HostDrainedExternalIntentKind? specialKind =
        HostDrainedExternalIntentKind.matchIntent(
      kind: rawIntent.trimmed(HostTelemetryKeys.kind),
      targetUri: targetUriRaw,
    );
    if (specialKind != HostDrainedExternalIntentKind.contactsCreate ||
        bridge is! HostDeviceExtendedOperationsConsumer) {
      return false;
    }

    Map<String, Object?> bodyJson = const <String, Object?>{};
    final String? rawBody = rawIntent.trimmed(HostTelemetryKeys.body);
    if (rawBody != null &&
        rawBody.startsWith(HostTelemetryDefaults.jsonObjectPrefix)) {
      try {
        final Object? decoded = jsonDecode(rawBody);
        if (decoded is Map<Object?, Object?>) {
          bodyJson = <String, Object?>{
            for (final MapEntry<Object?, Object?> e in decoded.entries)
              if (e.key != null) e.key.toString(): e.value,
          };
        }
      } on FormatException catch (err) {
        debugPrint(HostTelemetryDefaults.invalidContactsCreateJsonLog(err));
      }
    }

    final String? displayName =
        rawIntent.trimmed(HostContactEntry.displayNameKey) ??
            bodyJson.trimmed(HostContactEntry.displayNameKey) ??
            rawIntent.trimmed(HostCalendarEvent.titleKey);
    if (displayName != null) {
      await bridge.createContact(
        displayName: displayName,
        phone: rawIntent.trimmed(HostTelemetryKeys.phone) ??
            bodyJson.trimmed(HostTelemetryKeys.phone),
        email: rawIntent.trimmed(HostTelemetryKeys.email) ??
            bodyJson.trimmed(HostTelemetryKeys.email),
        organization: rawIntent.trimmed(HostContactEntry.organizationKey) ??
            bodyJson.trimmed(HostContactEntry.organizationKey),
        note: rawIntent.trimmed(HostContactEntry.noteKey) ??
            bodyJson.trimmed(HostContactEntry.noteKey) ??
            (bodyJson.isEmpty ? rawBody : null),
      );
    }
    return true;
  }

  Future<void> _drainPlatformIntentAndBroadcastQueues(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    if (_isAndroidHost) {
      await _drainAndroidBroadcastSubscriptions(bridge);
      await _drainPendingAndroidIntents(bridge);
    }
    if (_isAppleHost) {
      await _drainPendingAppleShortcuts(bridge);
    }
    if (_isIosHost) {
      await _drainPendingIosLiveActivities(bridge);
    }
    if (!_isMobileHost) {
      return;
    }
    await _drainPendingAiIntentReplies(bridge);
    await _pollAndIngestMobileEvents(bridge);
  }

  Future<void> _drainAndroidBroadcastSubscriptions(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    final List<Map<String, Object?>> pendingSubs =
        await _rustSyncBindings.drainPendingBroadcastSubscriptions();
    for (final Map<String, Object?> rawSub in pendingSubs) {
      final List<String> actions =
          rawSub.stringList(HostTelemetryKeys.actions, skipEmpty: true);
      if (actions.isEmpty) {
        continue;
      }
      final List<String> categories =
          rawSub.stringList(HostTelemetryKeys.categories, skipEmpty: true);
      final int minIntervalMs = rawSub.intOr(
        HostTelemetryKeys.minIntervalMs,
        HostTelemetryDefaults.defaultBroadcastMinIntervalMs,
      );
      if (bridge is HostDeviceExtendedOperationsConsumer) {
        await bridge.subscribeAndroidBroadcasts(
          actions: actions,
          categories: categories,
          minIntervalMs: minIntervalMs,
        );
      } else {
        await bridge.subscribeAndroidBroadcasts(
          actions: actions,
          minIntervalMs: minIntervalMs,
        );
      }
    }
  }

  Future<void> _drainPendingAndroidIntents(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    final List<Map<String, Object?>> pendingAndroidIntents =
        await _rustSyncBindings.drainPendingAndroidIntents();
    for (final Map<String, Object?> rawIntent in pendingAndroidIntents) {
      final String action = rawIntent.trimmedOrEmpty(HostTelemetryKeys.action);
      if (action.isEmpty) {
        continue;
      }
      final String rawMode = (rawIntent[HostTelemetryKeys.mode] ??
              HostTelemetryDefaults.defaultAndroidIntentMode)
          .toString()
          .trim();
      final String mode =
          HostAndroidIntentDispatchMode.tryFromWire(rawMode)?.wireName ??
              rawMode;
      final String? pendingIntentId =
          rawIntent.trimmed(HostTelemetryKeys.intentId);
      final Object? rawExtras = rawIntent[HostTelemetryKeys.extras];
      final Map<String, Object?> extras = rawExtras is Map<dynamic, dynamic>
          ? Map<String, Object?>.from(rawExtras)
          : const <String, Object?>{};
      final HostBridgeResult<Map<Object?, Object?>> dispatchRes =
          await bridge.dispatchAndroidIntent(
        action: action,
        mode: mode,
        intentId: pendingIntentId,
        packageName: rawIntent.rawString(HostTelemetryKeys.packageName),
        componentName: rawIntent.rawString(HostTelemetryKeys.componentName),
        dataUri: rawIntent.rawString(HostTelemetryKeys.dataUri),
        mimeType: rawIntent.rawString(HostTelemetryKeys.mimeType),
        categories: rawIntent.stringList(HostTelemetryKeys.categories),
        extras: extras,
      );
      if (pendingIntentId != null) {
        await _completeDispatchedIntentIfReady(
          intentId: pendingIntentId,
          dispatchResult: dispatchRes,
          fallbackHandler:
              rawIntent.trimmed(HostTelemetryKeys.packageName) ?? action,
          defaultResultCode: HostTelemetryDefaults.androidResultOk,
          defaultTainted: true,
          unavailableResultCode: HostTelemetryDefaults.androidResultCanceled,
        );
      }
    }
  }

  Future<void> _drainPendingAppleShortcuts(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    final List<Map<String, Object?>> pendingShortcuts =
        await _rustSyncBindings.drainPendingIosShortcuts();
    for (final Map<String, Object?> rawShortcut in pendingShortcuts) {
      final String? name = rawShortcut.trimmed(HostTelemetryKeys.name);
      if (name == null) {
        continue;
      }
      final String? pendingIntentId =
          rawShortcut.trimmed(HostTelemetryKeys.intentId);
      final HostBridgeResult<Map<Object?, Object?>> shortcutRes =
          await bridge.invokeIosShortcut(
        name: name,
        intentId: pendingIntentId,
        input: rawShortcut.extrasMap(HostTelemetryKeys.input),
      );
      if (pendingIntentId != null) {
        await _completeDispatchedIntentIfReady(
          intentId: pendingIntentId,
          dispatchResult: shortcutRes,
          fallbackHandler:
              HostTelemetryDefaults.fallbackShortcutHandlerUri(name),
          defaultResultCode: HostTelemetryDefaults.appleShortcutResultOk,
          defaultTainted: false,
          unavailableResultCode:
              HostTelemetryDefaults.appleShortcutResultFailed,
        );
      }
    }
  }

  Future<void> _completeDispatchedIntentIfReady({
    required String intentId,
    required HostBridgeResult<Map<Object?, Object?>> dispatchResult,
    required String fallbackHandler,
    required int defaultResultCode,
    required bool defaultTainted,
    required int unavailableResultCode,
  }) async {
    if (dispatchResult is HostBridgeValue<Map<Object?, Object?>>) {
      final Map<Object?, Object?> payload = dispatchResult.value;
      if (payload.dispatchStatus() != HostIntentDispatchStatus.pendingAsync) {
        await _rustSyncBindings.completeAndroidIntentResult(
          intentId: intentId,
          resolvedHandler: payload.trimmed(HostTelemetryKeys.resolvedHandler) ??
              fallbackHandler,
          resultCode: payload.intOr(
            HostTelemetryKeys.resultCode,
            defaultResultCode,
          ),
          dataUri: payload.trimmed(HostTelemetryKeys.dataUri),
          extras: payload.extrasMap(HostTelemetryKeys.extras),
          tainted:
              payload[HostTelemetryKeys.tainted] as bool? ?? defaultTainted,
        );
      }
      return;
    }
    await _rustSyncBindings.completeAndroidIntentResult(
      intentId: intentId,
      resolvedHandler: fallbackHandler,
      resultCode: unavailableResultCode,
      tainted: false,
    );
  }

  Future<void> _drainPendingIosLiveActivities(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    final List<Map<String, Object?>> pendingActivities =
        await _rustSyncBindings.drainPendingIosLiveActivities();
    for (final Map<String, Object?> rawAct in pendingActivities) {
      final String? actId = rawAct.trimmed(HostTelemetryKeys.activityId);
      final String? rawOp = rawAct.trimmed(HostTelemetryKeys.operation);
      final String? title = rawAct.trimmed(HostCalendarEvent.titleKey);
      if (actId == null || rawOp == null || title == null) {
        continue;
      }
      final String operation =
          HostIosLiveActivityOperation.tryFromWire(rawOp)?.wireName ?? rawOp;
      await bridge.updateIosLiveActivity(
        activityId: actId,
        operation: operation,
        title: title,
        subtitle: rawAct.trimmed(HostTelemetryKeys.subtitle),
        progress: (rawAct[HostTelemetryKeys.progress] as num?)?.toDouble(),
        badgeText: rawAct.trimmed(HostTelemetryKeys.badgeText),
      );
    }
  }

  Future<void> _drainPendingAiIntentReplies(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    final List<Map<String, Object?>> pendingReplies =
        await _rustSyncBindings.drainPendingAiIntentReplies();
    for (final Map<String, Object?> rawReply in pendingReplies) {
      final String? replyTargetId =
          rawReply.trimmed(HostTelemetryKeys.nativeIntentId) ??
              rawReply.trimmed(HostTelemetryKeys.intentId);
      if (replyTargetId == null) {
        continue;
      }
      final String? replacementText =
          rawReply.rawString(HostTelemetryKeys.replacementText);
      if (bridge is HostDeviceExtendedOperationsConsumer) {
        await bridge.replyAiIntent(
          intentId: replyTargetId,
          replacementText: replacementText,
          expectsReply: rawReply.isTrue(HostTelemetryKeys.expectsReply),
          resultExtras: rawReply.extrasMap(HostTelemetryKeys.resultExtras),
        );
      } else {
        await bridge.replyAiIntent(
          intentId: replyTargetId,
          replacementText: replacementText,
        );
      }
    }
  }

  Future<void> _pollAndIngestMobileEvents(
    HostDevicePlatformIntentsConsumer bridge,
  ) async {
    if (_missingMobileEventsBridges.contains(bridge)) {
      return;
    }
    final HostBridgeResult<Map<Object?, Object?>> pollRes =
        await bridge.pollMobileEvents(drain: true, excludeShareSheet: true);
    if (pollRes is HostBridgeUnavailable<Map<Object?, Object?>>) {
      if (pollRes.reason == HostBridgeUnavailableReason.missingPlugin) {
        if (_missingMobileEventsBridges.length >=
            HostTelemetryDefaults.maxMissingMobileEventsBridgesCache) {
          _missingMobileEventsBridges.clear();
        }
        _missingMobileEventsBridges.add(bridge);
      }
      return;
    }
    if (pollRes is! HostBridgeValue<Map<Object?, Object?>>) {
      return;
    }
    final Object? rawCompletedResults =
        pollRes.value[HostTelemetryKeys.completedIntentResults];
    if (rawCompletedResults is List<Object?>) {
      for (final Object? rawDone in rawCompletedResults) {
        if (rawDone is! Map<Object?, Object?>) {
          continue;
        }
        final String? intentId = rawDone.trimmed(HostTelemetryKeys.intentId);
        if (intentId == null) {
          continue;
        }
        await _rustSyncBindings.completeAndroidIntentResult(
          intentId: intentId,
          resolvedHandler: rawDone.trimmed(HostTelemetryKeys.resolvedHandler) ??
              HostTelemetryDefaults.fallbackCompletedIntentHandler,
          resultCode: rawDone.intOr(
            HostTelemetryKeys.resultCode,
            HostTelemetryDefaults.androidResultCanceled,
          ),
          dataUri: rawDone.trimmed(HostTelemetryKeys.dataUri),
          extras: rawDone.extrasMap(HostTelemetryKeys.extras),
          tainted: rawDone[HostTelemetryKeys.tainted] as bool? ?? true,
        );
      }
    }
    final Object? rawBroadcasts =
        pollRes.value[HostTelemetryKeys.broadcastEvents];
    if (rawBroadcasts is List<Object?>) {
      for (final Object? rawEvt in rawBroadcasts) {
        if (rawEvt is! Map<Object?, Object?>) {
          continue;
        }
        final String action = rawEvt.trimmedOrEmpty(HostTelemetryKeys.action);
        if (action.isEmpty) {
          continue;
        }
        await _rustSyncBindings.pushOsBroadcastEvent(
          action: action,
          senderPackage: rawEvt.trimmed(HostTelemetryKeys.senderPackage),
          dataUri: rawEvt.trimmed(HostTelemetryKeys.dataUri),
          extras: rawEvt.extrasMap(HostTelemetryKeys.extras),
        );
      }
    }
    final Object? rawAiIntents =
        pollRes.value[HostTelemetryKeys.pendingAiIntents];
    if (rawAiIntents is List<Object?>) {
      for (final Object? rawAi in rawAiIntents) {
        if (rawAi is! Map<Object?, Object?>) {
          continue;
        }
        final String kindRaw = (rawAi[HostTelemetryKeys.kind] ??
                rust_device_bridge.AiIntentKind.automationTrigger.wireKey)
            .toString();
        await _rustSyncBindings.pushInboundAiIntent(
          kind: rust_device_bridge.AiIntentKind.fromWire(kindRaw),
          nativeIntentId: rawAi.trimmed(HostTelemetryKeys.intentId),
          sourcePackage: rawAi.rawString(HostTelemetryKeys.sourcePackage),
          instruction: rawAi.rawString(HostTelemetryKeys.instruction),
          selectedText: rawAi.rawString(HostTelemetryKeys.selectedText),
          sharedUris: rawAi.stringList(HostTelemetryKeys.sharedUris),
          extras: rawAi.extrasMap(HostTelemetryKeys.extras),
          expectsReply: rawAi.isTrue(HostTelemetryKeys.expectsReply),
        );
      }
    }
  }
}
