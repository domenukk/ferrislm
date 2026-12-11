export "../../rust/api/catalogue.dart";
export "../../rust/api/device_bridge.dart"
    show
        AiIntentEnvelope,
        AiIntentKind,
        OsLocalModelRuntimeKind,
        OsModelAvailability,
        OsModelUnavailableReason,
        OsTeacherCompletion;
export "host_device_models.dart";
export "host_device_platform_intents_coordinator.dart";
export "host_device_rust_sync_bindings.dart";
export "host_device_telemetry_sync_coordinator.dart";
export "turn_control_and_handoff_ffi_bridge.dart";

import "package:flutter/foundation.dart" show debugPrint;
import "package:flutter/services.dart";

import "../../rust/api/catalogue.dart" as rust_catalogue;
import "../../rust/api/device_bridge.dart" as rust_device_bridge;
import "../constants/string_constants.dart";
import "host_device_models.dart";
import "host_device_platform_intents_coordinator.dart";
import "host_device_rust_sync_bindings.dart";
import "host_device_telemetry_sync_coordinator.dart";

/// Strongly-typed event discriminators forwarded to Rust OS-model stream ingestion.
enum _OsModelStreamEventKind {
  delta('delta'),
  complete('complete'),
  error('error');

  const _OsModelStreamEventKind(this.wireName);

  final String wireName;
}

/// Strongly-typed inbound platform-to-Dart method names delivered on the host
/// device bridge [MethodChannel].
enum _InboundHostChannelMethod {
  onShareIntentReady('onShareIntentReady'),
  onAssistIntentReady('onAssistIntentReady'),
  onOsModelStreamDelta('onOsModelStreamDelta'),
  onOsModelStreamComplete('onOsModelStreamComplete'),
  onOsModelStreamError('onOsModelStreamError');

  const _InboundHostChannelMethod(this.wireName);

  final String wireName;

  static _InboundHostChannelMethod? tryFromWire(String raw) {
    for (final _InboundHostChannelMethod method
        in _InboundHostChannelMethod.values) {
      if (method.wireName == raw) {
        return method;
      }
    }
    return null;
  }
}

/// Cross-platform Flutter implementation of `HostDeviceBridge` (`L65.2`, `L139.A.5`).
///
/// Communicates with the underlying native platform (iOS EventKit/Contacts/CoreLocation,
/// Android CalendarContract/ContactsContract/FusedLocation, macOS/Windows/Linux APIs)
/// via a unified [MethodChannel] and synchronizes live telemetry and queued actions
/// with the Rust `SystemHostDeviceBridge` over FFI.
class FlutterHostDeviceBridge
    implements
        HostDeviceOsModelOperationsConsumer,
        HostDeviceExtendedOperationsConsumer {
  static const String _methodContactsCreate = 'contacts_create';
  static const String _methodOsLocalModelAvailability =
      'os_local_model_availability';
  static const String _methodOsLocalModelStream = 'os_local_model_stream';
  static const String _defaultAndroidIntentMode = 'start_activity';
  static const String _defaultOsModelStreamErrorMessage =
      'OS local model stream failed';

  static const String _keyIntentId = 'intent_id';
  static const String _keyRequestId = 'request_id';
  static const String _keyPromptId = 'prompt_id';
  static const String _keyDelta = 'delta';
  static const String _keyFinalText = 'final_text';
  static const String _keyCompletionText = 'completion_text';
  static const String _keyMessage = 'message';
  static const String _keyError = 'error';
  static const String _keyEvent = 'event';
  static const String _keyQuery = 'query';
  static const String _keyPhone = 'phone';
  static const String _keyEmail = 'email';
  static const String _keyCoarse = 'coarse';
  static const String _keyRequestPermission = 'request_permission';
  static const String _keyMediaKind = 'media_kind';
  static const String _keyTitle = 'title';
  static const String _keyBody = 'body';
  static const String _keyFireAtIso = 'fire_at_iso';
  static const String _keyPathOrUri = 'path_or_uri';
  static const String _keyImageSource = 'image_source';
  static const String _keyLanguageHint = 'language_hint';
  static const String _keyStartTimeIso = 'start_time_iso';
  static const String _keyEndTimeIso = 'end_time_iso';
  static const String _keyStartDateIso = 'start_date_iso';
  static const String _keyEndDateIso = 'end_date_iso';

  /// Platform method channel for host device integrations.
  final MethodChannel _channel;

  /// Rust FFI synchronization bindings.
  final HostDeviceRustSyncBindings _rustSyncBindings;

  final HostDeviceTelemetrySyncCoordinator? _customTelemetrySyncCoordinator;
  final HostDevicePlatformIntentsCoordinator? _customPlatformIntentsCoordinator;

  /// Creates a [FlutterHostDeviceBridge] using the optional custom [channel] and coordinators.
  const FlutterHostDeviceBridge({
    MethodChannel channel = const MethodChannel(
      StringConstants.hostDeviceBridgeChannelName,
    ),
    HostDeviceRustSyncBindings rustSyncBindings =
        const HostDeviceRustSyncBindings.defaultFfi(),
    HostDeviceTelemetrySyncCoordinator? telemetrySyncCoordinator,
    HostDevicePlatformIntentsCoordinator? platformIntentsCoordinator,
  })  : _channel = channel,
        _rustSyncBindings = rustSyncBindings,
        _customTelemetrySyncCoordinator = telemetrySyncCoordinator,
        _customPlatformIntentsCoordinator = platformIntentsCoordinator;

  /// Active telemetry coordinator.
  HostDeviceTelemetrySyncCoordinator get telemetrySyncCoordinator =>
      _customTelemetrySyncCoordinator ??
      HostDeviceTelemetrySyncCoordinator(rustSyncBindings: _rustSyncBindings);

  /// Active platform intents coordinator.
  HostDevicePlatformIntentsCoordinator get platformIntentsCoordinator =>
      _customPlatformIntentsCoordinator ??
      HostDevicePlatformIntentsCoordinator(
        invoker: <R, T>(
          String method,
          Map<String, Object?>? arguments,
          T Function(R raw) decode,
        ) =>
            _invokeChannel(_channel, method, arguments, decode),
      );

  @override
  void ensureOsModelStreamMethodCallHandlerRegistered() {
    _channel.setMethodCallHandler(_handleIncomingOsModelStreamMethodCall);
  }

  static String _extractRequestId(Map<Object?, Object?> rawArgs) =>
      (rawArgs[_keyRequestId] ?? rawArgs[_keyPromptId] ?? '').toString();

  Future<Object?> _handleIncomingOsModelStreamMethodCall(
    MethodCall call,
  ) async {
    final _InboundHostChannelMethod? method =
        _InboundHostChannelMethod.tryFromWire(call.method);
    if (method == null) {
      return null;
    }
    final Map<Object?, Object?> rawArgs =
        call.arguments is Map<Object?, Object?>
            ? call.arguments as Map<Object?, Object?>
            : const <Object?, Object?>{};
    switch (method) {
      case _InboundHostChannelMethod.onShareIntentReady:
      case _InboundHostChannelMethod.onAssistIntentReady:
        debugPrint(
          '[HostDeviceBridge] Inbound ${method.wireName} materialized: '
          '${rawArgs[_keyIntentId]}',
        );
        return true;
      case _InboundHostChannelMethod.onOsModelStreamDelta:
        final String requestId = _extractRequestId(rawArgs);
        if (requestId.isEmpty) {
          return false;
        }
        final String delta = (rawArgs[_keyDelta] ?? '').toString();
        return telemetrySyncCoordinator.ingestOsModelStreamEvent(
          <String, Object?>{
            _keyEvent: _OsModelStreamEventKind.delta.wireName,
            _keyRequestId: requestId,
            _keyDelta: delta,
          },
        );
      case _InboundHostChannelMethod.onOsModelStreamComplete:
        final String requestId = _extractRequestId(rawArgs);
        if (requestId.isEmpty) {
          return false;
        }
        final String? finalText =
            (rawArgs[_keyFinalText] ?? rawArgs[_keyCompletionText])?.toString();
        return telemetrySyncCoordinator.ingestOsModelStreamEvent(
          <String, Object?>{
            _keyEvent: _OsModelStreamEventKind.complete.wireName,
            _keyRequestId: requestId,
            _keyFinalText: finalText,
          },
        );
      case _InboundHostChannelMethod.onOsModelStreamError:
        final String requestId = _extractRequestId(rawArgs);
        if (requestId.isEmpty) {
          return false;
        }
        final String message = (rawArgs[_keyMessage] ??
                rawArgs[_keyError] ??
                _defaultOsModelStreamErrorMessage)
            .toString();
        return telemetrySyncCoordinator.ingestOsModelStreamEvent(
          <String, Object?>{
            _keyEvent: _OsModelStreamEventKind.error.wireName,
            _keyRequestId: requestId,
            _keyMessage: message,
          },
        );
    }
  }

  /// Internal invocation handler mapping channel responses and errors.
  static Future<HostBridgeResult<T>> _invokeChannel<R, T>(
    MethodChannel channel,
    String method,
    Map<String, Object?>? arguments,
    T Function(R raw) decode,
  ) async {
    try {
      final R? raw = await channel.invokeMethod<R>(method, arguments);
      if (raw == null) {
        return HostBridgeUnavailable<T>(
          HostBridgeUnavailableReason.nullResponse,
          method: method,
        );
      }
      return HostBridgeValue<T>(decode(raw));
    } on MissingPluginException catch (err) {
      debugPrint(
        '[HostDeviceBridge] plugin unavailable invoking $method: $err',
      );
      return HostBridgeUnavailable<T>(
        HostBridgeUnavailableReason.missingPlugin,
        method: method,
      );
    } on PlatformException catch (err) {
      debugPrint(
        '[HostDeviceBridge] platform exception invoking $method (${err.code}): ${err.message}',
      );
      return HostBridgeUnavailable<T>(
        HostBridgeUnavailableReason.nullResponse,
        method: method,
      );
    }
  }

  /// Invokes [method] and maps a missing plugin or `null` answer to
  /// [HostBridgeUnavailable]; [decode] turns the raw answer into the typed value.
  Future<HostBridgeResult<T>> _invoke<R, T>(
    String method,
    Map<String, Object?>? arguments,
    T Function(R raw) decode,
  ) =>
      _invokeChannel<R, T>(_channel, method, arguments, decode);

  /// Decodes a channel list of maps into [T]; a non-map element is malformed.
  static List<T> _decodeList<T>(
    String method,
    List<Object?> raw,
    T Function(Map<Object?, Object?> map) decode,
  ) {
    final List<T> items = <T>[];
    for (final Object? element in raw) {
      if (element is! Map<Object?, Object?>) {
        throw FormatException(
          '$method: list element is not a map (got ${element.runtimeType})',
          element,
        );
      }
      items.add(decode(element));
    }
    return List<T>.unmodifiable(items);
  }

  @override
  Future<HostBridgeResult<List<HostCalendarEvent>>> listCalendarEvents({
    required String startIso,
    required String endIso,
  }) {
    return _invoke<List<Object?>, List<HostCalendarEvent>>(
      StringConstants.methodCalendarListEvents,
      <String, Object?>{
        HostCalendarEvent.startIsoKey: startIso,
        HostCalendarEvent.endIsoKey: endIso,
      },
      (List<Object?> raw) => _decodeList(
        StringConstants.methodCalendarListEvents,
        raw,
        HostCalendarEvent.fromMap,
      ),
    );
  }

  @override
  Future<HostBridgeResult<HostCalendarEvent>> createCalendarEvent(
    HostCalendarEvent draftEvent,
  ) {
    return _invoke<Map<Object?, Object?>, HostCalendarEvent>(
      StringConstants.methodCalendarCreateEvent,
      draftEvent.toMap(),
      HostCalendarEvent.fromMap,
    );
  }

  @override
  Future<HostBridgeResult<List<HostContactEntry>>> searchContacts(
    String query,
  ) {
    return _invoke<List<Object?>, List<HostContactEntry>>(
      StringConstants.methodContactsSearch,
      <String, Object?>{_keyQuery: query},
      (List<Object?> raw) => _decodeList(
        StringConstants.methodContactsSearch,
        raw,
        HostContactEntry.fromMap,
      ),
    );
  }

  /// Creates a new contact in the native OS address book (`contacts_create`).
  @override
  Future<HostBridgeResult<HostContactEntry>> createContact({
    required String displayName,
    String? phone,
    String? email,
    String? organization,
    String? note,
  }) {
    return _invoke<Map<Object?, Object?>, HostContactEntry>(
      _methodContactsCreate,
      <String, Object?>{
        HostContactEntry.displayNameKey: displayName,
        if (phone != null) _keyPhone: phone,
        if (email != null) _keyEmail: email,
        if (organization != null)
          HostContactEntry.organizationKey: organization,
        if (note != null) HostContactEntry.noteKey: note,
      },
      HostContactEntry.fromMap,
    );
  }

  @override
  Future<HostBridgeResult<HostGeoCoordinates>> getLocation({
    bool coarse = false,
    bool requestPermission = false,
  }) {
    return _invoke<Map<Object?, Object?>, HostGeoCoordinates>(
      StringConstants.methodDeviceGetLocation,
      <String, Object?>{
        _keyCoarse: coarse,
        if (requestPermission) _keyRequestPermission: true,
      },
      HostGeoCoordinates.fromMap,
    );
  }

  /// Queries hardware, OS, display, and app telemetry (`L73.B.1`).
  @override
  Future<HostBridgeResult<HostDeviceInfo>> getDeviceInfo() {
    return _invoke<Map<Object?, Object?>, HostDeviceInfo>(
      StringConstants.methodDeviceGetInfo,
      null,
      HostDeviceInfo.fromMap,
    );
  }

  @override
  Future<HostBridgeResult<HostDeviceStatus>> getDeviceStatus() {
    return _invoke<Map<Object?, Object?>, HostDeviceStatus>(
      StringConstants.methodDeviceGetStatus,
      null,
      HostDeviceStatus.fromMap,
    );
  }

  /// Launches an external OS app intent (`mailto:`, `tel:`, `sms:`, `maps:`, `https://`, or `share_file`).
  Future<HostBridgeResult<bool>> openAppIntent({
    required String uri,
    String? kind,
    String? recipient,
    String? subject,
    String? body,
  }) =>
      platformIntentsCoordinator.openAppIntent(
        uri: uri,
        kind: kind,
        recipient: recipient,
        subject: subject,
        body: body,
      );

  @override
  Future<HostBridgeResult<bool>> launchExternalIntent({
    required String targetUri,
    String? kind,
    String? title,
    String? body,
  }) =>
      platformIntentsCoordinator.launchExternalIntent(
        targetUri: targetUri,
        kind: kind,
        title: title,
        body: body,
      );

  /// Captures native media (`photo`, `screenshot`, or `audio_clip`) and returns the VFS path (`L65.5`).
  Future<HostBridgeResult<String>> captureMedia({required String mediaKind}) {
    return _invoke<String, String>(
      StringConstants.methodDeviceCaptureMedia,
      <String, Object?>{_keyMediaKind: mediaKind},
      (String path) => path,
    );
  }

  /// Schedules a local OS notification (`L65.5`).
  Future<HostBridgeResult<bool>> scheduleNotification({
    required String title,
    required String body,
    String? fireAtIso,
  }) {
    return _invoke<bool, bool>(
      StringConstants.methodDeviceScheduleNotification,
      <String, Object?>{
        _keyTitle: title,
        _keyBody: body,
        _keyFireAtIso: fireAtIso,
      },
      (bool scheduled) => scheduled,
    );
  }

  /// Canonical alias for [listCalendarEvents] matching the `calendar_query` tool (`L71.D.1`).
  Future<HostBridgeResult<List<HostCalendarEvent>>> queryCalendar({
    required String startIso,
    required String endIso,
  }) =>
      listCalendarEvents(startIso: startIso, endIso: endIso);

  /// Canonical alias for [createCalendarEvent] matching the `calendar_create` tool (`L71.D.1`).
  Future<HostBridgeResult<HostCalendarEvent>> createCalendar(
    HostCalendarEvent draftEvent,
  ) =>
      createCalendarEvent(draftEvent);

  /// Canonical alias for [getLocation] matching the `device_location` tool (`L71.D.1`).
  Future<HostBridgeResult<HostGeoCoordinates>> getDeviceLocation({
    bool coarse = false,
    bool requestPermission = true,
  }) =>
      getLocation(coarse: coarse, requestPermission: requestPermission);

  /// Extracts structured text blocks from an image via hardware NPU/ANE OCR (`L65.3`, `L71.D.1`, `L139.A.5`).
  Future<HostBridgeResult<HostOcrResult>> extractMediaOcr({
    required String pathOrUri,
    String? languageHint,
  }) async {
    final HostBridgeResult<HostOcrResult> res =
        await _invoke<Map<Object?, Object?>, HostOcrResult>(
      StringConstants.methodMediaOcr,
      <String, Object?>{
        _keyPathOrUri: pathOrUri,
        _keyImageSource: pathOrUri,
        _keyLanguageHint: languageHint,
      },
      HostOcrResult.fromMap,
    );
    if (res is HostBridgeValue<HostOcrResult>) {
      await _rustSyncBindings.syncHostOcrResult(
        pathOrUri: pathOrUri,
        result: res.value.toMap(),
      );
    }
    return res;
  }

  @override
  Future<HostBridgeResult<HostHealthSummary>> queryHealthSummary({
    required String startIso,
    required String endIso,
  }) =>
      _invoke<Map<Object?, Object?>, HostHealthSummary>(
        StringConstants.methodHealthSummary,
        <String, Object?>{
          HostCalendarEvent.startIsoKey: startIso,
          HostCalendarEvent.endIsoKey: endIso,
          _keyStartTimeIso: startIso,
          _keyEndTimeIso: endIso,
          _keyStartDateIso: startIso,
          _keyEndDateIso: endIso,
        },
        HostHealthSummary.fromMap,
      );

  /// Canonical alias for [getDeviceInfo] matching the `device_info` tool (`L73.B.1`).
  Future<HostBridgeResult<HostDeviceInfo>> queryDeviceInfo() => getDeviceInfo();

  /// Dispatches an Android Intent or PackageManager query (`android_intent`).
  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> dispatchAndroidIntent({
    required String action,
    String mode = _defaultAndroidIntentMode,
    String? intentId,
    String? packageName,
    String? componentName,
    String? dataUri,
    String? mimeType,
    List<String> categories = const <String>[],
    Map<String, Object?> extras = const <String, Object?>{},
  }) =>
      platformIntentsCoordinator.dispatchAndroidIntent(
        action: action,
        mode: mode,
        intentId: intentId,
        packageName: packageName,
        componentName: componentName,
        dataUri: dataUri,
        mimeType: mimeType,
        categories: categories,
        extras: extras,
      );

  /// Dynamically subscribes to Android `BroadcastReceiver` actions (`android_broadcast_subscribe`).
  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> subscribeAndroidBroadcasts({
    required List<String> actions,
    List<String> categories = const <String>[],
    int minIntervalMs = 250,
  }) =>
      platformIntentsCoordinator.subscribeAndroidBroadcasts(
        actions: actions,
        categories: categories,
        minIntervalMs: minIntervalMs,
      );

  /// Invokes an Apple Shortcut on iOS or macOS (`ios_shortcut`).
  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> invokeIosShortcut({
    required String name,
    String? intentId,
    Map<String, Object?> input = const <String, Object?>{},
  }) =>
      platformIntentsCoordinator.invokeIosShortcut(
        name: name,
        intentId: intentId,
        input: input,
      );

  /// Starts, updates, or ends an iOS Lock Screen / Dynamic Island Live Activity (`ios_live_activity`).
  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> updateIosLiveActivity({
    required String activityId,
    required String operation,
    required String title,
    String? subtitle,
    double? progress,
    String? badgeText,
  }) =>
      platformIntentsCoordinator.updateIosLiveActivity(
        activityId: activityId,
        operation: operation,
        title: title,
        subtitle: subtitle,
        progress: progress,
        badgeText: badgeText,
      );

  /// Polls buffered Android broadcast events, iOS Live Activities, and inbound OS AI Intents (`mobile_events_poll`).
  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> pollMobileEvents({
    bool drain = true,
    bool drainShareOnly = false,
    bool excludeShareSheet = false,
  }) =>
      platformIntentsCoordinator.pollMobileEvents(
        drain: drain,
        drainShareOnly: drainShareOnly,
        excludeShareSheet: excludeShareSheet,
      );

  /// Selectively drains ONLY inbound `share_sheet_payload` intents (`drain_share_sheet_intents`)
  /// without wiping non-share AI intents or broadcast buffers.
  Future<HostBridgeResult<Map<Object?, Object?>>> drainShareSheetIntents() =>
      platformIntentsCoordinator.drainShareSheetIntents();

  /// Replies to an inbound Android `ACTION_PROCESS_TEXT` or iOS Shortcut AI Intent (`ai_intent_reply`).
  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> replyAiIntent({
    required String intentId,
    String? replacementText,
    bool expectsReply = false,
    Map<String, Object?> resultExtras = const <String, Object?>{},
  }) =>
      platformIntentsCoordinator.replyAiIntent(
        intentId: intentId,
        replacementText: replacementText,
        expectsReply: expectsReply,
        resultExtras: resultExtras,
      );

  /// Synchronizes native platform telemetry into the Rust `SystemHostDeviceBridge`
  /// and flushes any pending Rust-created calendar events and external intents (`L139.A.5`).
  Future<void> syncNativeTelemetry({
    String? calendarStartIso,
    String? calendarEndIso,
    String contactsQuery = '',
    String? healthStartIso,
    String? healthEndIso,
  }) =>
      telemetrySyncCoordinator.syncNativeTelemetry(
        bridge: this,
        calendarStartIso: calendarStartIso,
        calendarEndIso: calendarEndIso,
        contactsQuery: contactsQuery,
        healthStartIso: healthStartIso,
        healthEndIso: healthEndIso,
      );

  /// Drains pending Rust-queued device actions and polls native OS broadcast/AI events.
  Future<void> drainSideEffectsAndPollEvents({
    bool refreshDeviceStatus = false,
  }) =>
      telemetrySyncCoordinator.drainSideEffectsAndPollEvents(
        bridge: this,
        refreshDeviceStatus: refreshDeviceStatus,
      );

  /// Enables or disables an on-device OS system model in the Rust catalogue (`L139.F.1`).
  Future<bool> setOsSystemModelEnabled({
    required String id,
    required bool enabled,
  }) =>
      _rustSyncBindings.setOsSystemModelEnabled(id: id, enabled: enabled);

  /// Parses per-turn routing override fields into a structured directive (`L139.F.1`).
  Future<rust_catalogue.TurnRoutingDirective> parseTurnRoutingDirective({
    String? cloudPolicy,
    String? pinModelId,
    String? pinTier,
  }) =>
      _rustSyncBindings.parseTurnRoutingDirective(
        cloudPolicy: cloudPolicy,
        pinModelId: pinModelId,
        pinTier: pinTier,
      );

  /// Pushes an external OS broadcast event into `MobileIntentRuntimeHandle::shared` (`L139.F.1`).
  Future<int> pushOsBroadcastEvent({
    required String action,
    String? senderPackage,
    String? dataUri,
    Map<String, Object?> extras = const <String, Object?>{},
  }) =>
      _rustSyncBindings.pushOsBroadcastEvent(
        action: action,
        senderPackage: senderPackage,
        dataUri: dataUri,
        extras: extras,
      );

  /// Pushes an inbound AI Intent into `MobileIntentRuntimeHandle::shared` (`L139.F.1`).
  Future<rust_device_bridge.AiIntentEnvelope> pushInboundAiIntent({
    required rust_device_bridge.AiIntentKind kind,
    String? nativeIntentId,
    String? sourcePackage,
    String? instruction,
    String? selectedText,
    List<String> sharedUris = const <String>[],
    Map<String, Object?> extras = const <String, Object?>{},
    bool expectsReply = false,
  }) =>
      _rustSyncBindings.pushInboundAiIntent(
        kind: kind,
        nativeIntentId: nativeIntentId,
        sourcePackage: sourcePackage,
        instruction: instruction,
        selectedText: selectedText,
        sharedUris: sharedUris,
        extras: extras,
        expectsReply: expectsReply,
      );

  /// Updates the cached OS local model availability reported by the mobile platform bridge (`L139.F.1`).
  Future<void> syncOsLocalModelAvailability({
    required rust_device_bridge.OsModelAvailability availability,
  }) =>
      _rustSyncBindings.syncOsLocalModelAvailability(
        availability: availability,
      );

  /// Probes the current OS local model availability from the Rust device bridge (`L139.F.1`).
  Future<rust_device_bridge.OsModelAvailability>
      probeOsLocalModelAvailability() =>
          _rustSyncBindings.probeOsLocalModelAvailability();

  /// Submits a pre-computed teacher completion from the OS local model runtime (`L139.F.1`).
  Future<void> submitOsLocalModelCompletion({
    required rust_device_bridge.OsTeacherCompletion completion,
  }) =>
      _rustSyncBindings.submitOsLocalModelCompletion(completion: completion);

  /// Clears all queued OS local model completions in the Rust device bridge (`L139.F.1`).
  Future<void> clearOsLocalModelCompletions() =>
      _rustSyncBindings.clearOsLocalModelCompletions();

  @override
  Future<HostBridgeResult<rust_device_bridge.OsModelAvailability>>
      queryNativeOsLocalModelAvailability() {
    ensureOsModelStreamMethodCallHandlerRegistered();
    return _invoke<Map<Object?, Object?>,
        rust_device_bridge.OsModelAvailability>(
      _methodOsLocalModelAvailability,
      null,
      (Map<Object?, Object?> raw) =>
          rust_device_bridge.OsModelAvailability.fromJson(
        <String, Object?>{
          for (final MapEntry<Object?, Object?> entry in raw.entries)
            if (entry.key != null) entry.key.toString(): entry.value,
        },
      ),
    );
  }

  @override
  Future<HostBridgeResult<Map<String, Object?>>> startNativeOsLocalModelStream(
    Map<String, Object?> requestPayload,
  ) {
    ensureOsModelStreamMethodCallHandlerRegistered();
    return _invoke<Map<Object?, Object?>, Map<String, Object?>>(
      _methodOsLocalModelStream,
      requestPayload,
      (Map<Object?, Object?> raw) => <String, Object?>{
        for (final MapEntry<Object?, Object?> entry in raw.entries)
          if (entry.key != null) entry.key.toString(): entry.value,
      },
    );
  }

  /// Polls pending `OsSystemChatRequest`s from the Rust `SharedOsSystemRuntimeRegistry` (`L166.B.1`).
  Future<List<Map<String, Object?>>> pollPendingOsModelRequests() =>
      telemetrySyncCoordinator.pollPendingOsModelRequests();

  /// Claims and launches any pending OS local model requests (`Apple FoundationModels` / `AICore`).
  Future<int> dispatchPendingOsModelRequests() =>
      telemetrySyncCoordinator.dispatchPendingOsModelRequests(this);

  /// Ingests an OS model streaming event (`delta`, `complete`, or `error`) into Rust (`L166.B.1`).
  Future<bool> ingestOsModelStreamEvent(Map<String, Object?> event) =>
      telemetrySyncCoordinator.ingestOsModelStreamEvent(event);

  /// Queries Android Termux bridge package, permissions, and directory status (`termux_bridge_status`).
  Future<HostBridgeResult<TermuxBridgeStatus>> queryTermuxBridgeStatus() =>
      platformIntentsCoordinator.queryTermuxBridgeStatus();

  /// Dispatches a command to Android Termux RunCommandService IPC (`termux_run_command`).
  Future<HostBridgeResult<TermuxRunCommandResult>> executeTermuxRunCommand({
    required String command,
    String? workdir,
    bool background = true,
    Map<String, String> env = const <String, String>{},
  }) =>
      platformIntentsCoordinator.executeTermuxRunCommand(
        command: command,
        workdir: workdir,
        background: background,
        env: env,
      );
}
