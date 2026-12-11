import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/host_device_bridge.dart';
import 'package:ferrislm_app/src/rust/api/system.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const MethodChannel testChannel = MethodChannel(
    StringConstants.hostDeviceBridgeChannelName,
  );

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(testChannel, null);
    setDeviceTelemetryOverrideForTesting(null);
  });

  group('L139.A.5: FlutterHostDeviceBridge.syncNativeTelemetry & Rust FFI', () {
    test(
      'syncNativeTelemetry syncs status, location, calendar, contacts, health, and flushes drained calendar creations + external intents',
      () async {
        final List<MethodCall> methodCalls = <MethodCall>[];

        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(testChannel, (MethodCall call) async {
          methodCalls.add(call);
          switch (call.method) {
            case StringConstants.methodDeviceGetStatus:
              return <String, Object?>{
                'battery_level_percent': 68,
                'battery_percent': 68,
                'is_charging': true,
                'is_low_power_mode': false,
                'network_type': 'ethernet',
                'is_metered_connection': false,
                'free_storage_bytes': 64 * 1024 * 1024 * 1024,
                'thermal_state': 'fair',
                'available_ram_bytes': 12 * 1024 * 1024 * 1024,
              };
            case StringConstants.methodDeviceGetLocation:
              return <String, Object?>{
                'latitude': 47.3769,
                'longitude': 8.5417,
                'accuracy_meters': 5.0,
                'altitude_m': 408.0,
                'street_address': 'Bahnhofstrasse 1',
                'city': 'Zurich',
                'country': 'Switzerland',
                'motion_state': 'walking',
              };
            case StringConstants.methodCalendarListEvents:
              return <Object?>[
                <String, Object?>{
                  'id': 'evt_native_1',
                  'title': 'Sprint Planning',
                  'location': 'Room 2B',
                  'start_iso': '2026-09-28T09:00:00Z',
                  'end_iso': '2026-09-28T10:00:00Z',
                  'attendees': <String>['alex@example.com'],
                },
              ];
            case StringConstants.methodContactsSearch:
              return <Object?>[
                <String, Object?>{
                  'display_name': 'Ada Lovelace',
                  'emails': <String>['ada@example.com'],
                  'phone_numbers': <String>['+41441112233'],
                  'organization': 'Analytical Engine Lab',
                },
              ];
            case StringConstants.methodHealthSummary:
              return <String, Object?>{
                'total_steps': 11250,
                'average_sleep_hours': 7.5,
                'resting_heart_rate_bpm': 56,
                'workout_sessions': 2,
              };
            case StringConstants.methodCalendarCreateEvent:
              final Map<Object?, Object?> args =
                  call.arguments as Map<Object?, Object?>;
              return <String, Object?>{
                'id': args['id'] ?? 'created_1',
                'title': args['title'] ?? 'Untitled',
                'location': args['location'],
                'start_iso': args['start_iso'] ?? '2026-09-29T12:00:00Z',
                'end_iso': args['end_iso'] ?? '2026-09-29T12:30:00Z',
                'attendees': args['attendees'] ?? const <String>[],
              };
            case StringConstants.methodAppOpenIntent:
              return true;
            case StringConstants.methodMediaOcr:
              return <String, Object?>{
                'text': 'Receipt Total CHF 18.50',
                'engine_name': 'VNRecognizeTextRequest',
                'latency_ms': 14,
                'blocks': <Object?>[
                  <String, Object?>{
                    'text': 'Receipt Total CHF 18.50',
                    'confidence': 0.98,
                    'bounding_box': <String, Object?>{
                      'x': 0.1,
                      'y': 0.2,
                      'width': 0.8,
                      'height': 0.1,
                    },
                  },
                ],
              };
            default:
              return null;
          }
        });

        bool attachedBridge = false;
        Map<String, Object?>? syncedStatus;
        Map<String, Object?>? syncedLocation;
        List<Map<String, Object?>>? syncedEvents;
        List<Map<String, Object?>>? syncedContacts;
        Map<String, Object?>? syncedHealth;
        Map<String, Object?>? syncedOcr;
        String? syncedOcrPath;

        final HostDeviceRustSyncBindings mockBindings =
            HostDeviceRustSyncBindings(
          attachSystemHostDeviceBridge: () async {
            attachedBridge = true;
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
            syncedStatus = <String, Object?>{
              'batteryPercent': batteryPercent,
              'isCharging': isCharging,
              'thermalState': thermalState,
              'networkType': networkType,
              'lowPowerMode': lowPowerMode,
              'availableRamBytes': availableRamBytes,
              'freeStorageBytes': freeStorageBytes,
              'isMetered': isMetered,
            };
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
            syncedLocation = <String, Object?>{
              'latitudeDeg': latitudeDeg,
              'longitudeDeg': longitudeDeg,
              'altitudeM': altitudeM,
              'accuracyM': accuracyM,
              'streetAddress': streetAddress,
              'city': city,
              'country': country,
              'motionState': motionState,
            };
          },
          syncHostCalendarEvents: ({
            required List<Map<String, Object?>> events,
          }) async {
            syncedEvents = events;
          },
          syncHostContacts: ({
            required List<Map<String, Object?>> contacts,
          }) async {
            syncedContacts = contacts;
          },
          syncHostHealthSummary: ({
            required Map<String, Object?> summary,
          }) async {
            syncedHealth = summary;
          },
          syncHostOcrResult: ({
            required String pathOrUri,
            required Map<String, Object?> result,
          }) async {
            syncedOcrPath = pathOrUri;
            syncedOcr = result;
          },
          drainCreatedCalendarEvents: () async => <Map<String, Object?>>[
            <String, Object?>{
              'event_id': 'evt_rust_created_1',
              'title': 'Agent Scheduled Deep Dive',
              'start_time_iso': '2026-09-29T15:00:00Z',
              'end_time_iso': '2026-09-29T15:45:00Z',
              'location': 'Conf Room C',
              'attendees': <String>['ada@example.com'],
            },
          ],
          drainLaunchedExternalIntents: () async => <Map<String, Object?>>[
            <String, Object?>{
              'kind': 'open_url',
              'target_uri': 'https://example.com/docs',
              'title': 'Documentation',
            },
          ],
        );

        final FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: testChannel,
          rustSyncBindings: mockBindings,
        );

        await bridge.syncNativeTelemetry(
          calendarStartIso: '2026-09-28T00:00:00Z',
          calendarEndIso: '2026-09-30T00:00:00Z',
          contactsQuery: 'Ada',
          healthStartIso: '2026-09-27',
          healthEndIso: '2026-09-28',
        );

        expect(attachedBridge, isTrue);
        expect(syncedStatus, isNotNull);
        expect(syncedStatus!['batteryPercent'], equals(68));
        expect(syncedStatus!['isCharging'], isTrue);
        expect(syncedStatus!['thermalState'], equals('fair'));
        expect(syncedStatus!['networkType'], equals('ethernet'));

        expect(syncedLocation, isNotNull);
        expect(syncedLocation!['city'], equals('Zurich'));
        expect(syncedLocation!['motionState'], equals('walking'));

        expect(syncedEvents, isNotNull);
        expect(syncedEvents, hasLength(1));
        expect(syncedEvents!.first['title'], equals('Sprint Planning'));

        expect(syncedContacts, isNotNull);
        expect(syncedContacts, hasLength(1));
        expect(syncedContacts!.first['display_name'], equals('Ada Lovelace'));

        expect(syncedHealth, isNotNull);
        expect(syncedHealth!['total_steps'], equals(11250));
        expect(syncedHealth!['resting_heart_rate_bpm'], equals(56));

        // Verify drained calendar event and external intent were forwarded to MethodChannel
        final Iterable<MethodCall> createCalls = methodCalls.where(
          (MethodCall c) =>
              c.method == StringConstants.methodCalendarCreateEvent,
        );
        expect(createCalls, hasLength(1));
        final Map<Object?, Object?> createdArgs =
            createCalls.first.arguments as Map<Object?, Object?>;
        expect(createdArgs['title'], equals('Agent Scheduled Deep Dive'));

        final Iterable<MethodCall> intentCalls = methodCalls.where(
          (MethodCall c) => c.method == StringConstants.methodAppOpenIntent,
        );
        expect(intentCalls, hasLength(1));
        final Map<Object?, Object?> intentArgs =
            intentCalls.first.arguments as Map<Object?, Object?>;
        expect(intentArgs['uri'], equals('https://example.com/docs'));

        // Verify extractMediaOcr syncs OCR result to Rust FFI
        final HostBridgeResult<HostOcrResult> ocrRes =
            await bridge.extractMediaOcr(
          pathOrUri: 'file:///tmp/receipt.png',
          languageHint: 'en-US',
        );
        expect(ocrRes, isA<HostBridgeValue<HostOcrResult>>());
        expect(syncedOcrPath, equals('file:///tmp/receipt.png'));
        expect(syncedOcr, isNotNull);
        expect(syncedOcr!['text'], equals('Receipt Total CHF 18.50'));
      },
    );

    test(
      'getDeviceStatus returns HostBridgeUnavailable when native plugin reports UNAVAILABLE PlatformException',
      () async {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(testChannel, (MethodCall call) async {
          throw PlatformException(
            code: 'UNAVAILABLE',
            message: 'Battery telemetry is unavailable on desktop Mac',
          );
        });

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: testChannel,
        );
        final HostBridgeResult<HostDeviceStatus> res =
            await bridge.getDeviceStatus();
        expect(res, isA<HostBridgeUnavailable<HostDeviceStatus>>());
      },
    );
  });

  group('L139.A.5: DefaultPlatformDetector & TurnControlAndHandoffFfiBridge',
      () {
    test(
      'DefaultPlatformDetector queries getDeviceTelemetry instead of hardcoded 16 GiB / supported fallbacks',
      () {
        final DefaultPlatformDetector customDetector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.linux,
          telemetryProvider: () => const DeviceTelemetrySnapshot(
            totalMemoryBytes: 24 * 1024 * 1024 * 1024,
            availableMemoryBytes: 18 * 1024 * 1024 * 1024,
            availableVramMib: 0,
            gpuOrNpuName: 'CPU Only Node',
            vulkanAvailable: false,
            vulkanSupportStatus: VulkanSupportStatus.missing,
          ),
        );

        expect(
          customDetector.getDeviceMemoryBytes(),
          equals(24 * 1024 * 1024 * 1024),
        );
        expect(customDetector.totalRamMb, equals(24 * 1024));
        expect(customDetector.availableRamMb, equals(18 * 1024));
        expect(
          customDetector.checkVulkanSupport(),
          equals(VulkanSupportStatus.missing),
        );
      },
    );

    test(
      'TurnControlAndHandoffFfiBridge wires turn-stepping, conversation pinning/handoff, and keybinding dispatch',
      () async {
        final List<String> log = <String>[];
        final TurnControlAndHandoffFfiBridge bridge =
            TurnControlAndHandoffFfiBridge(
          bindings: TurnControlAndHandoffBindings(
            pauseTurn: (String turn) async {
              log.add('pause:$turn');
            },
            inspectPausedTool: (String turn) async =>
                jsonEncode(<String, Object?>{
              'turn_id': turn,
              'call_id': 'call_42',
              'tool_name': 'deploy_service',
              'arguments': <String, Object?>{
                'target': 'prod',
                'dry_run': false,
              },
            }),
            stepTurn: (String turn, String? mutatedArgsJson) async {
              log.add('step:$turn:$mutatedArgsJson');
            },
            rejectPausedTool: (String turn, String? reason) async {
              log.add('reject:$turn:$reason');
            },
            steerTurn: (String conv, String text, Object? mode) async {
              log.add('steer:$conv:$text');
            },
            cancelToolCall: (String conv, String callId) async {
              log.add('cancel_tool:$conv:$callId');
            },
            steerRun: (String run, String note) async {
              log.add('steer_run:$run:$note');
            },
            grantRunBudget: (String run, BigInt additionalTokens) async {
              log.add('grant_budget:$run:$additionalTokens');
            },
            setConversationPinned: (String id, bool pinned) async {
              log.add('pin:$id:$pinned');
            },
            exportConversationHandoff: (String id) async =>
                '{"capsule_conv":"$id"}',
            importConversationHandoff: (String capsuleJson) async {
              log.add('import:$capsuleJson');
              return 'conv_imported_99';
            },
            handleComposerKeyEvent: (
              String keystrokeStr,
              String? activeTaint,
            ) async =>
                jsonEncode(<String, Object?>{
              'effect': 'handled',
              'keystroke': keystrokeStr,
            }),
            dispatchKeyAction: (String actionId) async =>
                jsonEncode(<String, Object?>{
              'dispatched': actionId,
            }),
          ),
        );

        await bridge.pauseTurn('turn_1');
        final PausedToolCallView? paused =
            await bridge.inspectPausedTool('turn_1');
        expect(paused, isNotNull);
        expect(paused!.toolName, equals('deploy_service'));
        expect(paused.arguments['target'], equals('prod'));

        await bridge.stepTurn(
          'turn_1',
          mutatedArguments: <String, Object?>{
            'target': 'staging',
            'dry_run': true,
          },
        );
        await bridge.rejectPausedTool('turn_1', reason: 'operator rejected');
        await bridge.steerTurn('conv_1', 'use staging');
        await bridge.cancelToolCall('conv_1', 'call_42');
        await bridge.steerRun('run_1', 'focus on tests');
        await bridge.grantRunBudget('run_1', 4096);
        await bridge.setConversationPinned('conv_1', pinned: true);

        final String capsule = await bridge.exportConversationHandoff('conv_1');
        expect(capsule, equals('{"capsule_conv":"conv_1"}'));
        final String importedId =
            await bridge.importConversationHandoff(capsule);
        expect(importedId, equals('conv_imported_99'));

        final Map<String, dynamic> keyEffect =
            await bridge.handleComposerKeyEvent('ctrl+k');
        expect(keyEffect['keystroke'], equals('ctrl+k'));

        final Map<String, dynamic> actionEffect =
            await bridge.dispatchKeyAction('app_command_palette');
        expect(actionEffect['dispatched'], equals('app_command_palette'));

        expect(
          log,
          containsAll(<String>[
            'pause:turn_1',
            'step:turn_1:{"target":"staging","dry_run":true}',
            'reject:turn_1:operator rejected',
            'steer:conv_1:use staging',
            'cancel_tool:conv_1:call_42',
            'steer_run:run_1:focus on tests',
            'grant_budget:run_1:4096',
            'pin:conv_1:true',
            'import:{"capsule_conv":"conv_1"}',
          ]),
        );
      },
    );

    test(
      'passive getLocation omits request_permission while explicit getDeviceLocation requests permission just-in-time',
      () async {
        final List<Map<Object?, Object?>> recordedArgs =
            <Map<Object?, Object?>>[];
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(testChannel, (MethodCall call) async {
          if (call.method == StringConstants.methodDeviceGetLocation) {
            recordedArgs.add(call.arguments as Map<Object?, Object?>);
            return <String, Object?>{
              'latitude': 47.3769,
              'longitude': 8.5417,
              'accuracy_meters': 5.0,
              'altitude_m': 408.0,
            };
          }
          return null;
        });

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge();
        await bridge.getLocation(coarse: true);
        await bridge.getDeviceLocation();

        expect(recordedArgs, hasLength(2));
        expect(recordedArgs[0], equals(<String, Object?>{'coarse': true}));
        expect(
          recordedArgs[1],
          equals(
              <String, Object?>{'coarse': false, 'request_permission': true}),
        );
      },
    );
  });
}
