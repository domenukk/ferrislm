import "dart:async";

import "package:ferrislm_app/src/core/constants/string_constants.dart";
import "package:ferrislm_app/src/core/services/host_device_models.dart";
import "package:ferrislm_app/src/core/services/host_device_platform_intents_coordinator.dart";
import "package:ferrislm_app/src/core/services/host_device_rust_sync_bindings.dart";
import "package:ferrislm_app/src/core/services/host_device_telemetry_sync_coordinator.dart";
import "package:ferrislm_app/src/rust/api/device_bridge.dart"
    as rust_device_bridge;
import "package:flutter_test/flutter_test.dart";

class _MockOsModelConsumer extends _MockHostDeviceConsumer
    implements HostDeviceOsModelOperationsConsumer {
  _MockOsModelConsumer()
      : super(
          deviceStatus: const HostDeviceStatus(
            batteryLevelPercent: 90,
            isCharging: true,
            isLowPowerMode: false,
            networkType: 'wifi',
            isMeteredConnection: false,
            freeStorageBytes: 1024,
          ),
          location: const HostGeoCoordinates(
            latitude: 0.0,
            longitude: 0.0,
            accuracyMeters: 1.0,
          ),
          calendarEvents: const <HostCalendarEvent>[],
          contacts: const <HostContactEntry>[],
          healthSummary: const HostHealthSummary(
            steps: 0,
            sleepDurationHours: 0.0,
            restingHeartRateBpm: 60,
            workoutSessions: 0,
          ),
        );

  final List<Map<String, Object?>> startedRequests = <Map<String, Object?>>[];
  final Map<String, Completer<HostBridgeResult<Map<String, Object?>>>>
      completers =
      <String, Completer<HostBridgeResult<Map<String, Object?>>>>{};
  HostBridgeResult<Map<String, Object?>>? immediateResult;

  @override
  void ensureOsModelStreamMethodCallHandlerRegistered() {}

  @override
  Future<HostBridgeResult<rust_device_bridge.OsModelAvailability>>
      queryNativeOsLocalModelAvailability() async =>
          const HostBridgeUnavailable<rust_device_bridge.OsModelAvailability>(
            HostBridgeUnavailableReason.missingPlugin,
            method: 'os_local_model_availability',
          );

  @override
  Future<HostBridgeResult<Map<String, Object?>>> startNativeOsLocalModelStream(
      Map<String, Object?> requestPayload) {
    startedRequests.add(requestPayload);
    if (immediateResult != null) {
      return Future<HostBridgeResult<Map<String, Object?>>>.value(
        immediateResult,
      );
    }
    final String reqId = (requestPayload['request_id'] ?? '').toString();
    return completers
        .putIfAbsent(
          reqId,
          () => Completer<HostBridgeResult<Map<String, Object?>>>(),
        )
        .future;
  }
}

class _MockHostDeviceConsumer implements HostDeviceOperationsConsumer {
  HostDeviceStatus deviceStatus;
  HostGeoCoordinates location;
  List<HostCalendarEvent> calendarEvents;
  List<HostContactEntry> contacts;
  HostHealthSummary healthSummary;

  final List<HostCalendarEvent> createdEvents = <HostCalendarEvent>[];
  final List<Map<String, String?>> launchedIntents = <Map<String, String?>>[];

  _MockHostDeviceConsumer({
    required this.deviceStatus,
    required this.location,
    required this.calendarEvents,
    required this.contacts,
    required this.healthSummary,
  });

  @override
  Future<HostBridgeResult<HostDeviceStatus>> getDeviceStatus() async =>
      HostBridgeValue<HostDeviceStatus>(deviceStatus);

  @override
  Future<HostBridgeResult<HostGeoCoordinates>> getLocation({
    bool coarse = false,
  }) async =>
      HostBridgeValue<HostGeoCoordinates>(location);

  @override
  Future<HostBridgeResult<List<HostCalendarEvent>>> listCalendarEvents({
    required String startIso,
    required String endIso,
  }) async =>
      HostBridgeValue<List<HostCalendarEvent>>(calendarEvents);

  @override
  Future<HostBridgeResult<List<HostContactEntry>>> searchContacts(
    String query,
  ) async =>
      HostBridgeValue<List<HostContactEntry>>(contacts);

  @override
  Future<HostBridgeResult<HostHealthSummary>> queryHealthSummary({
    required String startIso,
    required String endIso,
  }) async =>
      HostBridgeValue<HostHealthSummary>(healthSummary);

  @override
  Future<HostBridgeResult<HostCalendarEvent>> createCalendarEvent(
    HostCalendarEvent draftEvent,
  ) async {
    createdEvents.add(draftEvent);
    return HostBridgeValue<HostCalendarEvent>(draftEvent);
  }

  @override
  Future<HostBridgeResult<bool>> launchExternalIntent({
    required String targetUri,
    String? kind,
    String? title,
    String? body,
  }) async {
    launchedIntents.add(<String, String?>{
      'targetUri': targetUri,
      'kind': kind,
      'title': title,
      'body': body,
    });
    return const HostBridgeValue<bool>(true);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group("HostDeviceRustSyncBindings", () {
    test("instantiates and dispatches custom callbacks", () async {
      bool attached = false;
      int syncedBattery = 0;

      final HostDeviceRustSyncBindings bindings = HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {
          attached = true;
        },
        syncHostDeviceStatus: ({
          required int batteryPercent,
          required bool isCharging,
          required String thermalState,
          required String networkType,
          required bool lowPowerMode,
          int availableRamBytes = 0,
          int freeStorageBytes = 0,
          bool isMetered = false,
        }) async {
          syncedBattery = batteryPercent;
        },
        syncHostDeviceLocation: ({
          required double latitudeDeg,
          required double longitudeDeg,
          double? altitudeM,
          double? accuracyM,
          String? streetAddress,
          String? city,
          String? postalCode,
          String? country,
          String? timezone,
          String motionState = 'stationary',
          bool headphonesConnected = false,
        }) async {},
        syncHostCalendarEvents: ({
          required List<Map<String, Object?>> events,
        }) async {},
        syncHostContacts: ({
          required List<Map<String, Object?>> contacts,
        }) async {},
        syncHostHealthSummary: ({
          required Map<String, Object?> summary,
        }) async {},
        syncHostOcrResult: ({
          required String pathOrUri,
          required Map<String, Object?> result,
        }) async {},
        drainCreatedCalendarEvents: () async => <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async => <Map<String, Object?>>[],
      );

      await bindings.attachSystemHostDeviceBridge();
      expect(attached, isTrue);

      await bindings.syncHostDeviceStatus(
        batteryPercent: 88,
        isCharging: true,
        thermalState: "nominal",
        networkType: "wifi",
        lowPowerMode: false,
      );
      expect(syncedBattery, equals(88));
    });
  });

  group("HostDeviceTelemetrySyncCoordinator", () {
    test("buildWireCalendarEvent correctly structures event map", () {
      const HostCalendarEvent event = HostCalendarEvent(
        id: "evt_101",
        title: "Sprint Planning",
        startIso: "2026-10-05T10:00:00Z",
        endIso: "2026-10-05T11:00:00Z",
        location: "Virtual Room A",
        attendees: <String>["dev@example.com", "agent@example.com"],
      );

      final Map<String, Object?> wire =
          HostDeviceTelemetrySyncCoordinator.buildWireCalendarEvent(event);

      expect(wire['event_id'], equals("evt_101"));
      expect(wire['title'], equals("Sprint Planning"));
      expect(wire['start_time_iso'], equals("2026-10-05T10:00:00Z"));
      expect(wire['end_time_iso'], equals("2026-10-05T11:00:00Z"));
      expect(wire['location'], equals("Virtual Room A"));
      expect(
        wire['attendees'],
        equals(<String>["dev@example.com", "agent@example.com"]),
      );
    });

    test("buildWireContactEntry structures contact with sequence ID", () {
      const HostContactEntry contact = HostContactEntry(
        displayName: "Alice Developer",
        emails: <String>["alice@example.com"],
        phoneNumbers: <String>["+15550199"],
        organization: "AI Systems",
      );

      final Map<String, Object?> wire =
          HostDeviceTelemetrySyncCoordinator.buildWireContactEntry(contact, 42);

      expect(wire['contact_id'], equals("contact_42"));
      expect(wire['display_name'], equals("Alice Developer"));
      expect(wire['emails'], equals(<String>["alice@example.com"]));
      expect(wire['phones'], equals(<String>["+15550199"]));
      expect(wire['organization'], equals("AI Systems"));
    });

    test("buildWireHealthSummary structures health metrics", () {
      const HostHealthSummary health = HostHealthSummary(
        steps: 8420,
        sleepDurationHours: 7.5,
        restingHeartRateBpm: 62,
        workoutSessions: 1,
      );

      final Map<String, Object?> wire =
          HostDeviceTelemetrySyncCoordinator.buildWireHealthSummary(health);

      expect(wire['total_steps'], equals(8420));
      expect(wire['average_sleep_hours'], equals(7.5));
      expect(wire['resting_heart_rate_bpm'], equals(62));
      expect(wire['workout_sessions'], equals(1));
    });

    test(
        "parseDrainedCalendarEvent and parseDrainedIntent handle valid and fallback payloads",
        () {
      final HostCalendarEvent event =
          HostDeviceTelemetrySyncCoordinator.parseDrainedCalendarEvent(
        <String, Object?>{
          'event_id': 'rust_evt_1',
          'title': '1:1 Sync',
          'location': 'Meeting Pod 3',
        },
        defaultStartIso: "2026-10-05T14:00:00Z",
        defaultEndIso: "2026-10-05T14:30:00Z",
      );

      expect(event.id, equals("rust_evt_1"));
      expect(event.title, equals("1:1 Sync"));
      expect(event.startIso, equals("2026-10-05T14:00:00Z"));
      expect(event.endIso, equals("2026-10-05T14:30:00Z"));
      expect(event.location, equals("Meeting Pod 3"));

      final DrainedHostExternalIntent? intent =
          HostDeviceTelemetrySyncCoordinator.parseDrainedIntent(
        <String, Object?>{
          'target_uri': 'mailto:dev@example.com',
          'kind': 'email',
          'title': 'Review Notes',
          'body': 'Here is the audit summary.',
        },
      );

      expect(intent, isNotNull);
      expect(intent!.targetUri, equals("mailto:dev@example.com"));
      expect(intent.kind, equals("email"));
      expect(intent.title, equals("Review Notes"));
      expect(intent.body, equals("Here is the audit summary."));

      final DrainedHostExternalIntent? emptyIntent =
          HostDeviceTelemetrySyncCoordinator.parseDrainedIntent(
        <String, Object?>{'target_uri': ''},
      );
      expect(emptyIntent, isNull);
    });

    test("syncNativeTelemetry executes full coordination lifecycle", () async {
      final _MockHostDeviceConsumer mockConsumer = _MockHostDeviceConsumer(
        deviceStatus: const HostDeviceStatus(
          batteryLevelPercent: 95,
          isCharging: true,
          thermalState: "nominal",
          networkType: "wifi",
          isLowPowerMode: false,
          availableRamBytes: 8589934592,
          freeStorageBytes: 34359738368,
          isMeteredConnection: false,
        ),
        location: const HostGeoCoordinates(
          latitude: 37.422,
          longitude: -122.084,
          altitudeMeters: 10.5,
          accuracyMeters: 4.2,
          streetAddress: "1600 Amphitheatre Pkwy",
          city: "Mountain View",
          country: "USA",
          motionState: "walking",
        ),
        calendarEvents: const <HostCalendarEvent>[
          HostCalendarEvent(
            id: "cal_1",
            title: "Architecture Review",
            startIso: "2026-10-05T09:00:00Z",
            endIso: "2026-10-05T10:00:00Z",
          ),
        ],
        contacts: const <HostContactEntry>[
          HostContactEntry(
            displayName: "Bob Smith",
            emails: <String>["bob@example.com"],
            phoneNumbers: <String>["+15550144"],
          ),
        ],
        healthSummary: const HostHealthSummary(
          steps: 10500,
          sleepDurationHours: 8.0,
          restingHeartRateBpm: 58,
          workoutSessions: 2,
        ),
      );

      final List<Map<String, Object?>> recordedStatus =
          <Map<String, Object?>>[];
      final List<Map<String, Object?>> recordedLocation =
          <Map<String, Object?>>[];
      final List<Map<String, Object?>> recordedCalendar =
          <Map<String, Object?>>[];
      final List<Map<String, Object?>> recordedContacts =
          <Map<String, Object?>>[];
      final List<Map<String, Object?>> recordedHealth =
          <Map<String, Object?>>[];

      final HostDeviceRustSyncBindings bindings = HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {},
        syncHostDeviceStatus: ({
          required int batteryPercent,
          required bool isCharging,
          required String thermalState,
          required String networkType,
          required bool lowPowerMode,
          int availableRamBytes = 0,
          int freeStorageBytes = 0,
          bool isMetered = false,
        }) async {
          recordedStatus.add(<String, Object?>{
            'batteryPercent': batteryPercent,
            'isCharging': isCharging,
            'networkType': networkType,
          });
        },
        syncHostDeviceLocation: ({
          required double latitudeDeg,
          required double longitudeDeg,
          double? altitudeM,
          double? accuracyM,
          String? streetAddress,
          String? city,
          String? postalCode,
          String? country,
          String? timezone,
          String motionState = 'stationary',
          bool headphonesConnected = false,
        }) async {
          recordedLocation.add(<String, Object?>{
            'latitudeDeg': latitudeDeg,
            'longitudeDeg': longitudeDeg,
            'city': city,
          });
        },
        syncHostCalendarEvents: ({
          required List<Map<String, Object?>> events,
        }) async {
          recordedCalendar.addAll(events);
        },
        syncHostContacts: ({
          required List<Map<String, Object?>> contacts,
        }) async {
          recordedContacts.addAll(contacts);
        },
        syncHostHealthSummary: ({
          required Map<String, Object?> summary,
        }) async {
          recordedHealth.add(summary);
        },
        syncHostOcrResult: ({
          required String pathOrUri,
          required Map<String, Object?> result,
        }) async {},
        drainCreatedCalendarEvents: () async => <Map<String, Object?>>[
          <String, Object?>{
            'event_id': 'rust_created_42',
            'title': 'Agent Scheduled Meeting',
            'start_time_iso': '2026-10-05T15:00:00Z',
            'end_time_iso': '2026-10-05T15:30:00Z',
          },
        ],
        drainLaunchedExternalIntents: () async => <Map<String, Object?>>[
          <String, Object?>{
            'target_uri': 'https://ferrislm.dev:11434',
            'kind': 'browser',
            'title': 'Inference Gateway Monitor',
          },
        ],
      );

      final HostDeviceTelemetrySyncCoordinator coordinator =
          HostDeviceTelemetrySyncCoordinator(rustSyncBindings: bindings);

      await coordinator.syncNativeTelemetry(
        bridge: mockConsumer,
        calendarStartIso: "2026-10-05T00:00:00Z",
        calendarEndIso: "2026-10-05T23:59:59Z",
      );

      expect(recordedStatus, hasLength(1));
      expect(recordedStatus.first['batteryPercent'], equals(95));
      expect(recordedLocation, hasLength(1));
      expect(recordedLocation.first['city'], equals("Mountain View"));
      expect(recordedCalendar, hasLength(1));
      expect(recordedCalendar.first['event_id'], equals("cal_1"));
      expect(recordedContacts, hasLength(1));
      expect(recordedContacts.first['contact_id'], equals("contact_1"));
      expect(recordedHealth, hasLength(1));
      expect(recordedHealth.first['total_steps'], equals(10500));

      expect(mockConsumer.createdEvents, hasLength(1));
      expect(mockConsumer.createdEvents.first.id, equals("rust_created_42"));
      expect(mockConsumer.launchedIntents, hasLength(1));
      expect(
        mockConsumer.launchedIntents.first['targetUri'],
        equals("https://ferrislm.dev:11434"),
      );
    });

    test(
        "dispatchPendingOsModelRequests launches non-blocking, deduplicates in-flight IDs, and forwards completion",
        () async {
      final _MockOsModelConsumer mockOsConsumer = _MockOsModelConsumer();
      final List<Map<String, Object?>> ingestedEvents =
          <Map<String, Object?>>[];
      final HostDeviceRustSyncBindings noopBindings =
          HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {},
        syncHostDeviceStatus: ({
          required int batteryPercent,
          required bool isCharging,
          required String thermalState,
          required String networkType,
          required bool lowPowerMode,
          int availableRamBytes = 0,
          int freeStorageBytes = 0,
          bool isMetered = false,
        }) async {},
        syncHostDeviceLocation: ({
          required double latitudeDeg,
          required double longitudeDeg,
          double? altitudeM,
          double? accuracyM,
          String? streetAddress,
          String? city,
          String? postalCode,
          String? country,
          String? timezone,
          String motionState = 'stationary',
          bool headphonesConnected = false,
        }) async {},
        syncHostCalendarEvents: ({
          required List<Map<String, Object?>> events,
        }) async {},
        syncHostContacts: ({
          required List<Map<String, Object?>> contacts,
        }) async {},
        syncHostHealthSummary: ({
          required Map<String, Object?> summary,
        }) async {},
        syncHostOcrResult: ({
          required String pathOrUri,
          required Map<String, Object?> result,
        }) async {},
        drainCreatedCalendarEvents: () async => <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async => <Map<String, Object?>>[],
      );

      final HostDeviceTelemetrySyncCoordinator coordinator =
          HostDeviceTelemetrySyncCoordinator(
        rustSyncBindings: noopBindings,
        pollPendingOsModelRequests: () async => <Map<String, Object?>>[
          <String, Object?>{
            'request_id': 'os-req-dedup-1',
            'user_prompt': 'Hello Apple Intelligence',
          },
        ],
        ingestOsModelStreamEvent: (Map<String, Object?> event) async {
          ingestedEvents.add(event);
          return true;
        },
      );

      final int firstLaunched =
          await coordinator.dispatchPendingOsModelRequests(mockOsConsumer);
      expect(firstLaunched, equals(1));
      expect(mockOsConsumer.startedRequests, hasLength(1));

      // Second poll while still in flight must NOT double-dispatch.
      final int secondLaunched =
          await coordinator.dispatchPendingOsModelRequests(mockOsConsumer);
      expect(secondLaunched, equals(0));
      expect(mockOsConsumer.startedRequests, hasLength(1));

      // Complete the native call and verify safety-net complete event is ingested.
      mockOsConsumer.completers['os-req-dedup-1']!.complete(
        const HostBridgeValue<Map<String, Object?>>(<String, Object?>{
          'completion_text': 'Hello from Apple Intelligence!',
        }),
      );
      await Future<void>.delayed(Duration.zero);

      expect(ingestedEvents, hasLength(1));
      expect(ingestedEvents.first['event'], equals('complete'));
      expect(ingestedEvents.first['request_id'], equals('os-req-dedup-1'));
      expect(
        ingestedEvents.first['final_text'],
        equals('Hello from Apple Intelligence!'),
      );
    });

    test(
        "dispatchPendingOsModelRequests ingests error event when native bridge is unavailable",
        () async {
      final _MockOsModelConsumer mockOsConsumer = _MockOsModelConsumer()
        ..immediateResult = const HostBridgeUnavailable<Map<String, Object?>>(
          HostBridgeUnavailableReason.missingPlugin,
          method: 'os_local_model_stream',
        );
      final List<Map<String, Object?>> ingestedEvents =
          <Map<String, Object?>>[];
      final HostDeviceRustSyncBindings noopBindings =
          HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {},
        syncHostDeviceStatus: ({
          required int batteryPercent,
          required bool isCharging,
          required String thermalState,
          required String networkType,
          required bool lowPowerMode,
          int availableRamBytes = 0,
          int freeStorageBytes = 0,
          bool isMetered = false,
        }) async {},
        syncHostDeviceLocation: ({
          required double latitudeDeg,
          required double longitudeDeg,
          double? altitudeM,
          double? accuracyM,
          String? streetAddress,
          String? city,
          String? postalCode,
          String? country,
          String? timezone,
          String motionState = 'stationary',
          bool headphonesConnected = false,
        }) async {},
        syncHostCalendarEvents: ({
          required List<Map<String, Object?>> events,
        }) async {},
        syncHostContacts: ({
          required List<Map<String, Object?>> contacts,
        }) async {},
        syncHostHealthSummary: ({
          required Map<String, Object?> summary,
        }) async {},
        syncHostOcrResult: ({
          required String pathOrUri,
          required Map<String, Object?> result,
        }) async {},
        drainCreatedCalendarEvents: () async => <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async => <Map<String, Object?>>[],
      );

      final HostDeviceTelemetrySyncCoordinator coordinator =
          HostDeviceTelemetrySyncCoordinator(
        rustSyncBindings: noopBindings,
        pollPendingOsModelRequests: () async => <Map<String, Object?>>[
          <String, Object?>{
            'request_id': 'os-req-unavail-1',
            'user_prompt': 'Ping',
          },
        ],
        ingestOsModelStreamEvent: (Map<String, Object?> event) async {
          ingestedEvents.add(event);
          return true;
        },
      );

      final int launched =
          await coordinator.dispatchPendingOsModelRequests(mockOsConsumer);
      expect(launched, equals(1));
      await Future<void>.delayed(Duration.zero);

      expect(ingestedEvents, hasLength(1));
      expect(ingestedEvents.first['event'], equals('error'));
      expect(ingestedEvents.first['request_id'], equals('os-req-unavail-1'));
      expect(
        ingestedEvents.first['message'].toString(),
        contains('os_local_model_stream'),
      );
    });
  });

  group("HostDevicePlatformIntentsCoordinator", () {
    test(
        "dispatches app intent, android intent, iOS shortcut, and AI intent reply",
        () async {
      final List<String> dispatchedMethods = <String>[];
      final List<Map<String, Object?>?> dispatchedArgs =
          <Map<String, Object?>?>[];

      final HostDevicePlatformIntentsCoordinator coordinator =
          HostDevicePlatformIntentsCoordinator(
        invoker: <R, T>(
          String method,
          Map<String, Object?>? arguments,
          T Function(R raw) decode,
        ) async {
          dispatchedMethods.add(method);
          dispatchedArgs.add(arguments);
          if (T == bool) {
            return HostBridgeValue<T>(true as T);
          }
          return HostBridgeValue<T>(<Object?, Object?>{'status': 'ok'} as T);
        },
      );

      final HostBridgeResult<bool> appIntentRes =
          await coordinator.openAppIntent(
        uri: "mailto:support@example.com",
        recipient: "Support",
        subject: "Help Request",
        body: "Detailed inquiry",
      );
      expect(appIntentRes, isA<HostBridgeValue<bool>>());
      expect(
          dispatchedMethods.last, equals(StringConstants.methodAppOpenIntent));
      expect(dispatchedArgs.last?['uri'], equals("mailto:support@example.com"));

      final HostBridgeResult<bool> externalIntentRes =
          await coordinator.launchExternalIntent(
        targetUri: "maps:37.422,-122.084",
        kind: "maps",
        title: "Observatory",
      );
      expect(externalIntentRes, isA<HostBridgeValue<bool>>());
      expect(dispatchedArgs.last?['uri'], equals("maps:37.422,-122.084"));

      final HostBridgeResult<Map<Object?, Object?>> androidIntentRes =
          await coordinator.dispatchAndroidIntent(
        action: "android.intent.action.VIEW",
        packageName: "com.android.chrome",
        dataUri: "https://example.com",
      );
      expect(androidIntentRes, isA<HostBridgeValue<Map<Object?, Object?>>>());
      expect(dispatchedMethods.last, equals("android_intent"));
      expect(
          dispatchedArgs.last?['action'], equals("android.intent.action.VIEW"));

      final HostBridgeResult<Map<Object?, Object?>> shortcutRes =
          await coordinator.invokeIosShortcut(
        name: "MorningBriefing",
        input: <String, Object?>{'date': '2026-10-05'},
      );
      expect(shortcutRes, isA<HostBridgeValue<Map<Object?, Object?>>>());
      expect(dispatchedMethods.last, equals("ios_shortcut"));
      expect(dispatchedArgs.last?['name'], equals("MorningBriefing"));

      final HostBridgeResult<Map<Object?, Object?>> liveActivityRes =
          await coordinator.updateIosLiveActivity(
        activityId: "activity_01",
        operation: "update",
        title: "Background Task Running",
        progress: 0.75,
      );
      expect(liveActivityRes, isA<HostBridgeValue<Map<Object?, Object?>>>());
      expect(dispatchedMethods.last, equals("ios_live_activity"));
      expect(dispatchedArgs.last?['progress'], equals(0.75));

      final HostBridgeResult<Map<Object?, Object?>> replyRes =
          await coordinator.replyAiIntent(
        intentId: "intent_99",
        replacementText: "Processed replacement text.",
      );
      expect(replyRes, isA<HostBridgeValue<Map<Object?, Object?>>>());
      expect(dispatchedMethods.last, equals("ai_intent_reply"));
      expect(dispatchedArgs.last?['intent_id'], equals("intent_99"));
    });
  });
}
