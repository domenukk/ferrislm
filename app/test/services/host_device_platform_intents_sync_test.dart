import 'package:ferrislm_app/src/core/services/host_device_bridge.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakePlatformIntentsBridge implements HostDevicePlatformIntentsConsumer {
  final List<Map<String, Object?>> dispatchedIntents = <Map<String, Object?>>[];
  final List<Map<String, Object?>> invokedShortcuts = <Map<String, Object?>>[];
  final List<Map<String, Object?>> updatedLiveActivities =
      <Map<String, Object?>>[];
  final List<Map<String, Object?>> registeredBroadcastSubs =
      <Map<String, Object?>>[];
  final List<Map<String, Object?>> sentAiReplies = <Map<String, Object?>>[];
  final List<bool> excludeShareSheetFlags = <bool>[];
  List<Map<Object?, Object?>> nextCompletedIntentResults =
      <Map<Object?, Object?>>[];
  int deviceInfoReadCount = 0;
  int queryHandlersProbeCount = 0;
  int statusReadCount = 0;
  int pollMobileEventsCount = 0;
  bool returnMissingPluginOnPoll = false;
  bool returnPendingAsyncOnShortcut = false;

  @override
  Future<HostBridgeResult<HostDeviceInfo>> getDeviceInfo() async {
    deviceInfoReadCount += 1;
    return const HostBridgeValue<HostDeviceInfo>(
      HostDeviceInfo(
        osFamily: 'android',
        osVersion: '15',
        apiLevel: 35,
        systemVersion: 'Android 15 (API 35)',
        deviceModel: 'Google Pixel Fold',
        manufacturer: 'Google',
        cpuArch: 'arm64-v8a',
        cpuCores: 8,
        physicalCores: 8,
        gpuNpuAdapter: 'Vulkan',
        totalRamBytes: 12884901888,
        displayWidthPx: 2208,
        displayHeightPx: 1840,
        displayDpi: 420.0,
        locale: 'en-US',
        timezone: 'UTC',
        appVersion: '0.2.0',
        appBuildNumber: '1',
      ),
    );
  }

  @override
  Future<HostBridgeResult<HostDeviceStatus>> getDeviceStatus() async {
    statusReadCount += 1;
    return const HostBridgeValue<HostDeviceStatus>(
      HostDeviceStatus(
        batteryLevelPercent: 87,
        isCharging: true,
        isLowPowerMode: false,
        networkType: 'wifi',
        isMeteredConnection: false,
        freeStorageBytes: 64424509440,
        availableRamBytes: 6442450944,
        thermalState: 'nominal',
      ),
    );
  }

  @override
  Future<HostBridgeResult<HostGeoCoordinates>> getLocation({
    bool coarse = false,
  }) async =>
      const HostBridgeUnavailable<HostGeoCoordinates>(
        HostBridgeUnavailableReason.nullResponse,
        method: 'device_get_location',
      );

  @override
  Future<HostBridgeResult<List<HostCalendarEvent>>> listCalendarEvents({
    required String startIso,
    required String endIso,
  }) async =>
      const HostBridgeValue<List<HostCalendarEvent>>(<HostCalendarEvent>[]);

  @override
  Future<HostBridgeResult<List<HostContactEntry>>> searchContacts(
    String query,
  ) async =>
      const HostBridgeValue<List<HostContactEntry>>(<HostContactEntry>[]);

  @override
  Future<HostBridgeResult<HostHealthSummary>> queryHealthSummary({
    required String startIso,
    required String endIso,
  }) async =>
      const HostBridgeUnavailable<HostHealthSummary>(
        HostBridgeUnavailableReason.nullResponse,
        method: 'health_summary',
      );

  @override
  Future<HostBridgeResult<HostCalendarEvent>> createCalendarEvent(
    HostCalendarEvent draftEvent,
  ) async =>
      HostBridgeValue<HostCalendarEvent>(draftEvent);

  @override
  Future<HostBridgeResult<bool>> launchExternalIntent({
    required String targetUri,
    String? kind,
    String? title,
    String? body,
  }) async =>
      const HostBridgeValue<bool>(true);

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> dispatchAndroidIntent({
    required String action,
    String mode = 'start_activity',
    String? intentId,
    String? packageName,
    String? componentName,
    String? dataUri,
    String? mimeType,
    List<String> categories = const <String>[],
    Map<String, Object?> extras = const <String, Object?>{},
  }) async {
    if (mode == 'query_handlers') {
      queryHandlersProbeCount += 1;
      if (action == 'android.intent.action.VIEW') {
        return const HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
          'status': 'handlers_discovered',
          'handlers': <Object?>[
            <Object?, Object?>{
              'package_name': 'com.android.chrome',
              'component_name': 'com.google.android.apps.chrome.Main',
              'label': 'Chrome',
              'supported_actions': <Object?>['android.intent.action.VIEW'],
              'exported': true,
            },
          ],
        });
      }
      if (action == 'android.intent.action.SEND') {
        return const HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
          'status': 'handlers_discovered',
          'handlers': <Object?>[
            <Object?, Object?>{
              'package_name': 'com.android.chrome',
              'component_name': 'com.google.android.apps.chrome.Main',
              'label': 'Chrome',
              'supported_actions': <Object?>['android.intent.action.SEND'],
              'exported': true,
            },
          ],
        });
      }
      return const HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
        'status': 'handlers_discovered',
        'handlers': <Object?>[],
      });
    }
    dispatchedIntents.add(<String, Object?>{
      'mode': mode,
      'action': action,
      'package_name': packageName,
      'data_uri': dataUri,
      'extras': extras,
    });
    if (mode == 'start_activity_for_result') {
      return const HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
        'status': 'completed',
        'resolved_handler': 'com.android.documentsui',
        'result_code': -1,
        'data_uri': 'content://picked/1',
        'extras': <Object?, Object?>{'picked_count': 1},
        'tainted': true,
      });
    }
    return const HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
      'status': 'dispatched',
    });
  }

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> subscribeAndroidBroadcasts({
    required List<String> actions,
    int minIntervalMs = 250,
  }) async {
    registeredBroadcastSubs.add(<String, Object?>{
      'actions': actions,
      'min_interval_ms': minIntervalMs,
    });
    return const HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
      'subscription_id': 'evt_0001',
    });
  }

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> invokeIosShortcut({
    required String name,
    String? intentId,
    Map<String, Object?> input = const <String, Object?>{},
  }) async {
    invokedShortcuts.add(<String, Object?>{
      'name': name,
      'intent_id': intentId,
      'input': input,
    });
    return HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
      'status': returnPendingAsyncOnShortcut ? 'pending_async' : 'completed',
      if (intentId != null) 'intent_id': intentId,
      'resolved_handler': 'shortcuts://$name',
      'result_code': 0,
      'extras': <Object?, Object?>{'output': 'done'},
      'tainted': false,
    });
  }

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> updateIosLiveActivity({
    required String activityId,
    required String operation,
    required String title,
    String? subtitle,
    double? progress,
    String? badgeText,
  }) async {
    updatedLiveActivities.add(<String, Object?>{
      'activity_id': activityId,
      'operation': operation,
      'title': title,
      'progress': progress,
    });
    return HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
      'activity_id': activityId,
      'active': operation != 'end',
    });
  }

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> pollMobileEvents({
    bool drain = true,
    bool drainShareOnly = false,
    bool excludeShareSheet = false,
  }) async {
    pollMobileEventsCount += 1;
    excludeShareSheetFlags.add(excludeShareSheet);
    if (returnMissingPluginOnPoll) {
      return const HostBridgeUnavailable<Map<Object?, Object?>>(
        HostBridgeUnavailableReason.missingPlugin,
        method: 'mobile_events_poll',
      );
    }
    final List<Map<Object?, Object?>> completed =
        List<Map<Object?, Object?>>.from(nextCompletedIntentResults);
    if (drain) {
      nextCompletedIntentResults.clear();
    }
    return HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
      'broadcast_events': const <Object?>[
        <Object?, Object?>{
          'action': 'android.intent.action.BATTERY_CHANGED',
          'sender_package': 'android',
          'data_uri': '',
          'extras': <Object?, Object?>{'level': 87, 'plugged': 2},
        },
      ],
      'completed_intent_results': completed,
      'pending_ai_intents': const <Object?>[
        <Object?, Object?>{
          'intent_id': 'native_ai_99',
          'kind': 'process_selected_text',
          'source_package': 'com.google.android.gm',
          'instruction': 'Summarize',
          'selected_text': 'Body',
          'expects_reply': true,
        },
      ],
    });
  }

  @override
  Future<HostBridgeResult<Map<Object?, Object?>>> replyAiIntent({
    required String intentId,
    String? replacementText,
  }) async {
    sentAiReplies.add(<String, Object?>{
      'intent_id': intentId,
      'replacement_text': replacementText,
    });
    return HostBridgeValue<Map<Object?, Object?>>(<Object?, Object?>{
      'intent_id': intentId,
    });
  }
}

void main() {
  test(
    'syncNativeTelemetry syncs Android device_info, merges PackageManager handlers, and drainSideEffectsAndPollEvents flushes intents/subscriptions/replies/broadcasts',
    () async {
      Map<String, Object?>? syncedInfo;
      List<Map<String, Object?>>? syncedHandlers;
      final List<Map<String, Object?>> pushedBroadcasts =
          <Map<String, Object?>>[];
      final List<Map<String, Object?>> completedIntentResults =
          <Map<String, Object?>>[];
      final List<String?> pushedNativeAiIds = <String?>[];
      bool servedPendingOnce = false;

      final HostDeviceRustSyncBindings bindings = HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {},
        syncHostDeviceInfo: ({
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
        }) async {
          syncedInfo = <String, Object?>{
            'os_family': osFamily,
            'api_level': apiLevel,
            'device_model': deviceModel,
            'manufacturer': manufacturer,
            'cpu_cores': cpuCores,
            'display_width_px': displayWidthPx,
            'display_height_px': displayHeightPx,
          };
        },
        syncInstalledIntentHandlers: ({
          required List<Map<String, Object?>> handlers,
        }) async {
          syncedHandlers = handlers;
        },
        drainPendingAndroidIntents: () async {
          if (servedPendingOnce) {
            return const <Map<String, Object?>>[];
          }
          return <Map<String, Object?>>[
            <String, Object?>{
              'mode': 'start_activity',
              'action': 'android.intent.action.VIEW',
              'data_uri': 'http://127.0.0.1:8000',
              'extras': <String, Object?>{'source': 'python_automation'},
            },
            <String, Object?>{
              'intent_id': 'int_0009',
              'mode': 'start_activity_for_result',
              'action': 'android.intent.action.OPEN_DOCUMENT',
              'package_name': 'com.android.documentsui',
              'mime_type': 'text/plain',
            },
          ];
        },
        completeAndroidIntentResult: ({
          required String intentId,
          required String resolvedHandler,
          required int resultCode,
          String? dataUri,
          Map<String, Object?> extras = const <String, Object?>{},
          bool tainted = true,
        }) async {
          completedIntentResults.add(<String, Object?>{
            'intent_id': intentId,
            'resolved_handler': resolvedHandler,
            'result_code': resultCode,
            'data_uri': dataUri,
            'extras': extras,
            'tainted': tainted,
          });
        },
        drainPendingBroadcastSubscriptions: () async {
          if (servedPendingOnce) {
            return const <Map<String, Object?>>[];
          }
          return <Map<String, Object?>>[
            <String, Object?>{
              'subscription_id': 'evt_0001',
              'actions': <String>['android.intent.action.BATTERY_CHANGED'],
              'min_interval_ms': 500,
            },
          ];
        },
        drainPendingAiIntentReplies: () async {
          if (servedPendingOnce) {
            return const <Map<String, Object?>>[];
          }
          servedPendingOnce = true;
          return <Map<String, Object?>>[
            <String, Object?>{
              'intent_id': 'int_0007',
              'native_intent_id': 'native_ai_99',
              'replacement_text': 'Normalized summary',
            },
          ];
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
        drainCreatedCalendarEvents: () async => const <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async =>
            const <Map<String, Object?>>[],
        pushOsBroadcastEvent: ({
          required String action,
          String? senderPackage,
          String? dataUri,
          Map<String, Object?> extras = const <String, Object?>{},
        }) async {
          pushedBroadcasts.add(<String, Object?>{
            'action': action,
            'sender_package': senderPackage,
            'extras': extras,
          });
          return 1;
        },
        pushInboundAiIntent: ({
          required AiIntentKind kind,
          String? nativeIntentId,
          String? sourcePackage,
          String? instruction,
          String? selectedText,
          List<String> sharedUris = const <String>[],
          Map<String, Object?> extras = const <String, Object?>{},
          bool expectsReply = false,
        }) async {
          pushedNativeAiIds.add(nativeIntentId);
          return AiIntentEnvelope(
            intentId: 'int_0007',
            nativeIntentId: nativeIntentId,
            kind: kind,
            sourcePackage: sourcePackage,
            instruction: instruction,
            selectedText: selectedText,
            sharedUris: sharedUris,
            extras: extras,
            expectsReply: expectsReply,
          );
        },
      );

      final _FakePlatformIntentsBridge bridge = _FakePlatformIntentsBridge();
      final HostDeviceTelemetrySyncCoordinator coordinator =
          HostDeviceTelemetrySyncCoordinator(
        rustSyncBindings: bindings,
        isAndroidHost: true,
        isMobileHost: true,
      );

      await coordinator.syncNativeTelemetry(bridge: bridge);

      expect(syncedInfo, isNotNull);
      expect(syncedInfo!['os_family'], 'android');
      expect(syncedInfo!['api_level'], 35);
      expect(syncedInfo!['device_model'], 'Google Pixel Fold');
      expect(syncedInfo!['manufacturer'], 'Google');
      expect(syncedInfo!['display_width_px'], 2208);

      expect(syncedHandlers, hasLength(1));
      expect(syncedHandlers!.single['package_name'], 'com.android.chrome');
      expect(
        syncedHandlers!.single['supported_actions'],
        <String>['android.intent.action.SEND', 'android.intent.action.VIEW'],
      );

      expect(bridge.registeredBroadcastSubs, hasLength(1));
      expect(
        bridge.registeredBroadcastSubs.single['actions'],
        <String>['android.intent.action.BATTERY_CHANGED'],
      );
      expect(bridge.dispatchedIntents, hasLength(2));
      expect(
        bridge.dispatchedIntents.first['data_uri'],
        'http://127.0.0.1:8000',
      );
      expect(completedIntentResults, hasLength(1));
      expect(completedIntentResults.single['intent_id'], 'int_0009');
      expect(completedIntentResults.single['result_code'], -1);
      expect(
        completedIntentResults.single['data_uri'],
        'content://picked/1',
      );
      expect(bridge.sentAiReplies, hasLength(1));
      expect(bridge.sentAiReplies.single['intent_id'], 'native_ai_99');
      expect(pushedNativeAiIds, contains('native_ai_99'));
      expect(bridge.excludeShareSheetFlags, contains(true));
      expect(pushedBroadcasts, hasLength(1));
      expect(
        pushedBroadcasts.single['action'],
        'android.intent.action.BATTERY_CHANGED',
      );
      expect(bridge.statusReadCount, 1);

      await coordinator.drainSideEffectsAndPollEvents(
        bridge: bridge,
        refreshDeviceStatus: true,
      );
      expect(bridge.statusReadCount, 2);
    },
  );

  test(
    'desktop host skips Android intent probes, broadcast/intent drains, and mobile_events_poll',
    () async {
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
        drainCreatedCalendarEvents: () async => const <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async =>
            const <Map<String, Object?>>[],
      );
      final _FakePlatformIntentsBridge bridge = _FakePlatformIntentsBridge();
      final HostDeviceTelemetrySyncCoordinator desktopCoordinator =
          HostDeviceTelemetrySyncCoordinator(
        rustSyncBindings: bindings,
        isAndroidHost: false,
        isMobileHost: false,
      );

      await desktopCoordinator.syncNativeTelemetry(bridge: bridge);
      await desktopCoordinator.drainSideEffectsAndPollEvents(bridge: bridge);

      expect(bridge.deviceInfoReadCount, 0);
      expect(bridge.queryHandlersProbeCount, 0);
      expect(bridge.dispatchedIntents, isEmpty);
      expect(bridge.registeredBroadcastSubs, isEmpty);
      expect(bridge.sentAiReplies, isEmpty);
      expect(bridge.pollMobileEventsCount, 0);
    },
  );

  test(
    'non-Android mobile host skips Android probes and sticky-suppresses mobile_events_poll on missingPlugin',
    () async {
      final HostDeviceRustSyncBindings bindings = HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {},
        syncHostDeviceInfo: ({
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
        }) async {},
        drainPendingAiIntentReplies: () async => const <Map<String, Object?>>[],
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
        drainCreatedCalendarEvents: () async => const <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async =>
            const <Map<String, Object?>>[],
      );
      final _FakePlatformIntentsBridge bridge = _FakePlatformIntentsBridge()
        ..returnMissingPluginOnPoll = true;
      final HostDeviceTelemetrySyncCoordinator iosCoordinator =
          HostDeviceTelemetrySyncCoordinator(
        rustSyncBindings: bindings,
        isAndroidHost: false,
        isMobileHost: true,
      );

      await iosCoordinator.syncNativeTelemetry(bridge: bridge);
      await iosCoordinator.drainSideEffectsAndPollEvents(bridge: bridge);
      await iosCoordinator.drainSideEffectsAndPollEvents(bridge: bridge);

      expect(bridge.deviceInfoReadCount, 1);
      expect(bridge.queryHandlersProbeCount, 0);
      expect(bridge.pollMobileEventsCount, 1);
    },
  );

  test(
    'Apple iOS and macOS hosts drain pending Shortcuts, Live Activities, and async callback completions',
    () async {
      final List<Map<String, Object?>> completedResults =
          <Map<String, Object?>>[];
      bool servedMacShortcut = false;
      bool servedIosPending = false;

      final HostDeviceRustSyncBindings macBindings = HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {},
        syncHostDeviceInfo: ({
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
        }) async {},
        drainPendingIosShortcuts: () async {
          if (servedMacShortcut) {
            return const <Map<String, Object?>>[];
          }
          servedMacShortcut = true;
          return <Map<String, Object?>>[
            <String, Object?>{
              'intent_id': 'int_0042',
              'name': 'BuildSummary',
              'input': <String, Object?>{'format': 'md'},
            },
          ];
        },
        completeAndroidIntentResult: ({
          required String intentId,
          required String resolvedHandler,
          required int resultCode,
          String? dataUri,
          Map<String, Object?> extras = const <String, Object?>{},
          bool tainted = true,
        }) async {
          completedResults.add(<String, Object?>{
            'intent_id': intentId,
            'resolved_handler': resolvedHandler,
            'result_code': resultCode,
            'data_uri': dataUri,
            'extras': extras,
            'tainted': tainted,
          });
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
        drainCreatedCalendarEvents: () async => const <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async =>
            const <Map<String, Object?>>[],
      );

      final _FakePlatformIntentsBridge macBridge = _FakePlatformIntentsBridge();
      final HostDeviceTelemetrySyncCoordinator macCoordinator =
          HostDeviceTelemetrySyncCoordinator(
        rustSyncBindings: macBindings,
        isAndroidHost: false,
        isMobileHost: false,
        isAppleHost: true,
      );
      await macCoordinator.drainSideEffectsAndPollEvents(bridge: macBridge);

      expect(macBridge.invokedShortcuts, hasLength(1));
      expect(macBridge.invokedShortcuts.single['name'], 'BuildSummary');
      expect(macBridge.pollMobileEventsCount, 0);
      expect(completedResults, hasLength(1));
      expect(completedResults.single['intent_id'], 'int_0042');
      expect(completedResults.single['result_code'], 0);

      completedResults.clear();
      final _FakePlatformIntentsBridge iosBridge = _FakePlatformIntentsBridge()
        ..returnPendingAsyncOnShortcut = true;
      final HostDeviceRustSyncBindings iosBindings = HostDeviceRustSyncBindings(
        attachSystemHostDeviceBridge: () async {},
        drainPendingAiIntentReplies: () async => const <Map<String, Object?>>[],
        drainPendingIosShortcuts: () async {
          if (servedIosPending) {
            return const <Map<String, Object?>>[];
          }
          servedIosPending = true;
          return <Map<String, Object?>>[
            <String, Object?>{
              'intent_id': 'int_0099',
              'name': 'AsyncShortcut',
            },
          ];
        },
        drainPendingIosLiveActivities: () async => <Map<String, Object?>>[
          <String, Object?>{
            'activity_id': 'live_1',
            'operation': 'start',
            'title': 'Agent Running',
            'progress': 0.75,
          },
        ],
        completeAndroidIntentResult: ({
          required String intentId,
          required String resolvedHandler,
          required int resultCode,
          String? dataUri,
          Map<String, Object?> extras = const <String, Object?>{},
          bool tainted = true,
        }) async {
          completedResults.add(<String, Object?>{
            'intent_id': intentId,
            'data_uri': dataUri,
            'result_code': resultCode,
          });
        },
        pushOsBroadcastEvent: ({
          required String action,
          String? senderPackage,
          String? dataUri,
          Map<String, Object?> extras = const <String, Object?>{},
        }) async =>
            1,
        pushInboundAiIntent: ({
          required AiIntentKind kind,
          String? nativeIntentId,
          String? sourcePackage,
          String? instruction,
          String? selectedText,
          List<String> sharedUris = const <String>[],
          Map<String, Object?> extras = const <String, Object?>{},
          bool expectsReply = false,
        }) async =>
            AiIntentEnvelope(intentId: 'int_0100', kind: kind),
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
        drainCreatedCalendarEvents: () async => const <Map<String, Object?>>[],
        drainLaunchedExternalIntents: () async =>
            const <Map<String, Object?>>[],
      );
      final HostDeviceTelemetrySyncCoordinator iosCoordinator =
          HostDeviceTelemetrySyncCoordinator(
        rustSyncBindings: iosBindings,
        isAndroidHost: false,
        isMobileHost: true,
        isAppleHost: true,
      );

      // First pump: shortcut returns pending_async -> must NOT prematurely complete int_0099!
      await iosCoordinator.drainSideEffectsAndPollEvents(bridge: iosBridge);
      expect(iosBridge.updatedLiveActivities, hasLength(1));
      expect(completedResults, isEmpty);

      // Second pump: x-callback-url arrives in completed_intent_results -> completes int_0099!
      iosBridge.nextCompletedIntentResults.add(<Object?, Object?>{
        'intent_id': 'int_0099',
        'resolved_handler': 'com.apple.shortcuts',
        'result_code': 0,
        'data_uri': 'ferrislm://intent-result/int_0099?result=ok',
        'tainted': true,
      });
      await iosCoordinator.drainSideEffectsAndPollEvents(bridge: iosBridge);
      expect(completedResults, hasLength(1));
      expect(completedResults.single['intent_id'], 'int_0099');
      expect(
        completedResults.single['data_uri'],
        'ferrislm://intent-result/int_0099?result=ok',
      );
    },
  );
}
