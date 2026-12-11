import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/host_device_bridge.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const MethodChannel channel = MethodChannel(
    StringConstants.hostDeviceBridgeChannelName,
  );
  final TestDefaultBinaryMessenger messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final List<MethodCall> receivedCalls = <MethodCall>[];

  void setHandler(Future<Object?> Function(MethodCall call) handler) {
    messenger.setMockMethodCallHandler(channel, (MethodCall call) {
      receivedCalls.add(call);
      return handler(call);
    });
  }

  setUp(receivedCalls.clear);
  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  group('HostDeviceBridge Channel Name', () {
    test('uses canonical com.ferrislm.app/host_device_bridge channel name', () {
      expect(
        StringConstants.hostDeviceBridgeChannelName,
        'com.ferrislm.app/host_device_bridge',
      );
    });
  });

  group('FlutterHostDeviceBridge Calendar Operations', () {
    test(
      'listCalendarEvents and queryCalendar invoke calendar_list_events',
      () async {
        setHandler(
          (MethodCall call) async => <Map<String, Object?>>[
            <String, Object?>{
              'id': 'evt_001',
              'title': 'Standup Meeting',
              'start_iso': '2026-09-20T09:00:00Z',
              'end_iso': '2026-09-20T09:30:00Z',
              'location': 'Room Zurich',
              'attendees': <String>['ferris@example.com'],
            },
          ],
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<List<HostCalendarEvent>> result =
            await bridge.listCalendarEvents(
          startIso: '2026-09-20T00:00:00Z',
          endIso: '2026-09-20T23:59:59Z',
        );

        expect(result, isA<HostBridgeValue<List<HostCalendarEvent>>>());
        final List<HostCalendarEvent> events =
            (result as HostBridgeValue<List<HostCalendarEvent>>).value;
        expect(events.length, 1);
        expect(events.first.id, 'evt_001');
        expect(events.first.title, 'Standup Meeting');
        expect(events.first.location, 'Room Zurich');
        expect(events.first.attendees, <String>['ferris@example.com']);

        expect(
          receivedCalls.single.method,
          StringConstants.methodCalendarListEvents,
        );
        expect(receivedCalls.single.arguments, <String, Object?>{
          'start_iso': '2026-09-20T00:00:00Z',
          'end_iso': '2026-09-20T23:59:59Z',
        });

        // Alias queryCalendar
        receivedCalls.clear();
        final HostBridgeResult<List<HostCalendarEvent>> aliasResult =
            await bridge.queryCalendar(
          startIso: '2026-09-20T00:00:00Z',
          endIso: '2026-09-20T23:59:59Z',
        );
        expect(aliasResult, isA<HostBridgeValue<List<HostCalendarEvent>>>());
        expect(
          receivedCalls.single.method,
          StringConstants.methodCalendarListEvents,
        );
      },
    );

    test(
      'createCalendarEvent and createCalendar invoke calendar_create_event',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'id': 'evt_002',
            'title': 'Sprint Planning',
            'start_iso': '2026-09-20T14:00:00Z',
            'end_iso': '2026-09-20T15:00:00Z',
            'location': 'Online',
            'attendees': <String>['alex@example.com'],
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        const HostCalendarEvent draft = HostCalendarEvent(
          id: 'draft_1',
          title: 'Sprint Planning',
          startIso: '2026-09-20T14:00:00Z',
          endIso: '2026-09-20T15:00:00Z',
          location: 'Online',
          attendees: <String>['alex@example.com'],
        );

        final HostBridgeResult<HostCalendarEvent> result =
            await bridge.createCalendarEvent(draft);
        expect(result, isA<HostBridgeValue<HostCalendarEvent>>());
        final HostCalendarEvent created =
            (result as HostBridgeValue<HostCalendarEvent>).value;
        expect(created.id, 'evt_002');
        expect(created.title, 'Sprint Planning');
        expect(
          receivedCalls.single.method,
          StringConstants.methodCalendarCreateEvent,
        );

        // Alias createCalendar
        receivedCalls.clear();
        final HostBridgeResult<HostCalendarEvent> aliasResult =
            await bridge.createCalendar(draft);
        expect(aliasResult, isA<HostBridgeValue<HostCalendarEvent>>());
        expect(
          receivedCalls.single.method,
          StringConstants.methodCalendarCreateEvent,
        );
      },
    );
  });

  group('FlutterHostDeviceBridge Contacts & Location', () {
    test('searchContacts forwards query and decodes entries', () async {
      setHandler(
        (MethodCall call) async => <Map<String, Object?>>[
          <String, Object?>{
            'display_name': 'Sarah Connor',
            'emails': <String>['sarah@example.com'],
            'phone_numbers': <String>['+14155552671'],
            'organization': 'Cyberdyne Resistance',
          },
        ],
      );

      const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
        channel: channel,
      );
      final HostBridgeResult<List<HostContactEntry>> result =
          await bridge.searchContacts('Sarah');

      expect(result, isA<HostBridgeValue<List<HostContactEntry>>>());
      final List<HostContactEntry> contacts =
          (result as HostBridgeValue<List<HostContactEntry>>).value;
      expect(contacts.length, 1);
      expect(contacts.first.displayName, 'Sarah Connor');
      expect(contacts.first.emails, <String>['sarah@example.com']);
      expect(contacts.first.phoneNumbers, <String>['+14155552671']);
      expect(contacts.first.organization, 'Cyberdyne Resistance');

      expect(receivedCalls.single.method, StringConstants.methodContactsSearch);
      expect(receivedCalls.single.arguments, <String, Object?>{
        'query': 'Sarah',
      });
    });

    test(
      'getLocation and getDeviceLocation decode coordinates and telemetry',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'latitude': 47.3769,
            'longitude': 8.5417,
            'accuracy_meters': 4.5,
            'locality': 'Zurich',
            'altitude_m': 408.0,
            'motion_state': 'stationary',
            'city': 'Zurich',
            'country': 'Switzerland',
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<HostGeoCoordinates> result =
            await bridge.getLocation(coarse: false);

        expect(result, isA<HostBridgeValue<HostGeoCoordinates>>());
        final HostGeoCoordinates coords =
            (result as HostBridgeValue<HostGeoCoordinates>).value;
        expect(coords.latitude, 47.3769);
        expect(coords.longitude, 8.5417);
        expect(coords.accuracyMeters, 4.5);
        expect(coords.locality, 'Zurich');
        expect(coords.altitudeMeters, 408.0);
        expect(coords.motionState, 'stationary');
        expect(coords.city, 'Zurich');
        expect(coords.country, 'Switzerland');

        expect(
          receivedCalls.single.method,
          StringConstants.methodDeviceGetLocation,
        );
        expect(receivedCalls.single.arguments, <String, Object?>{
          'coarse': false,
        });

        // Alias getDeviceLocation
        receivedCalls.clear();
        final HostBridgeResult<HostGeoCoordinates> aliasResult =
            await bridge.getDeviceLocation(coarse: true);
        expect(aliasResult, isA<HostBridgeValue<HostGeoCoordinates>>());
        expect(receivedCalls.single.arguments, <String, Object?>{
          'coarse': true,
          'request_permission': true,
        });
      },
    );
  });

  group('FlutterHostDeviceBridge Device Status & Telemetry', () {
    test(
      'getDeviceStatus decodes full hardware and thermal telemetry',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'battery_level_percent': 85,
            'is_charging': true,
            'is_low_power_mode': false,
            'network_type': 'wifi',
            'is_metered_connection': false,
            'free_storage_bytes': 15000000000,
            'thermal_state': 'nominal',
            'available_ram_bytes': 3500000000,
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<HostDeviceStatus> result =
            await bridge.getDeviceStatus();

        expect(result, isA<HostBridgeValue<HostDeviceStatus>>());
        final HostDeviceStatus status =
            (result as HostBridgeValue<HostDeviceStatus>).value;
        expect(status.batteryLevelPercent, 85);
        expect(status.isCharging, isTrue);
        expect(status.isLowPowerMode, isFalse);
        expect(status.networkType, 'wifi');
        expect(status.isMeteredConnection, isFalse);
        expect(status.freeStorageBytes, 15000000000);
        expect(status.thermalState, 'nominal');
        expect(status.availableRamBytes, 3500000000);
        expect(
          receivedCalls.single.method,
          StringConstants.methodDeviceGetStatus,
        );
      },
    );
  });

  group('FlutterHostDeviceBridge OCR & Health Metrics', () {
    test(
      'extractMediaOcr invokes media_ocr and parses blocks and coordinates',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'text': 'Receipt Total: \$42.50',
            'engine_name': 'VNRecognizeTextRequest',
            'latency_ms': 32,
            'blocks': <Map<String, Object?>>[
              <String, Object?>{
                'text': 'Receipt Total: \$42.50',
                'confidence': 0.99,
                'bounding_box': <String, Object?>{
                  'x': 0.1,
                  'y': 0.2,
                  'width': 0.8,
                  'height': 0.05,
                },
              },
            ],
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<HostOcrResult> result =
            await bridge.extractMediaOcr(
          pathOrUri: '/tmp/receipt.png',
          languageHint: 'en-US',
        );

        expect(result, isA<HostBridgeValue<HostOcrResult>>());
        final HostOcrResult ocr =
            (result as HostBridgeValue<HostOcrResult>).value;
        expect(ocr.text, 'Receipt Total: \$42.50');
        expect(ocr.engineName, 'VNRecognizeTextRequest');
        expect(ocr.latencyMs, 32);
        expect(ocr.blocks.length, 1);
        expect(ocr.blocks.first.confidence, 0.99);
        expect(ocr.blocks.first.boundingBox.x, 0.1);
        expect(ocr.blocks.first.boundingBox.y, 0.2);
        expect(ocr.blocks.first.boundingBox.width, 0.8);
        expect(ocr.blocks.first.boundingBox.height, 0.05);

        expect(receivedCalls.single.method, StringConstants.methodMediaOcr);
        expect(receivedCalls.single.arguments, <String, Object?>{
          'path_or_uri': '/tmp/receipt.png',
          'image_source': '/tmp/receipt.png',
          'language_hint': 'en-US',
        });
      },
    );

    test(
      'queryHealthSummary invokes health_summary and decodes metrics',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'steps': 9500,
            'total_steps': 9500,
            'sleep_duration_hours': 8.0,
            'average_sleep_hours': 8.0,
            'resting_heart_rate_bpm': 58,
            'workout_sessions': 2,
            'workouts': 2,
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<HostHealthSummary> result =
            await bridge.queryHealthSummary(
          startIso: '2026-09-13T00:00:00Z',
          endIso: '2026-09-20T00:00:00Z',
        );

        expect(result, isA<HostBridgeValue<HostHealthSummary>>());
        final HostHealthSummary health =
            (result as HostBridgeValue<HostHealthSummary>).value;
        expect(health.steps, 9500);
        expect(health.sleepDurationHours, 8.0);
        expect(health.restingHeartRateBpm, 58);
        expect(health.workoutSessions, 2);

        expect(
          receivedCalls.single.method,
          StringConstants.methodHealthSummary,
        );
        expect(
          (receivedCalls.single.arguments
              as Map<Object?, Object?>)['start_iso'],
          '2026-09-13T00:00:00Z',
        );
      },
    );
  });

  group('FlutterHostDeviceBridge App Intent, Media, & Notifications', () {
    test('openAppIntent passes recipient, subject, body, and uri', () async {
      setHandler((MethodCall call) async => true);

      const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
        channel: channel,
      );
      final HostBridgeResult<bool> result = await bridge.openAppIntent(
        uri: 'mailto:developer@ferrislm.ai',
        recipient: 'developer@ferrislm.ai',
        subject: 'Bug report',
        body: 'Here is the bug details.',
      );

      expect(result, isA<HostBridgeValue<bool>>());
      expect((result as HostBridgeValue<bool>).value, isTrue);
      expect(receivedCalls.single.method, StringConstants.methodAppOpenIntent);
      expect(receivedCalls.single.arguments, <String, Object?>{
        'uri': 'mailto:developer@ferrislm.ai',
        'recipient': 'developer@ferrislm.ai',
        'subject': 'Bug report',
        'body': 'Here is the bug details.',
      });
    });

    test('captureMedia forwards media_kind and returns path', () async {
      setHandler((MethodCall call) async => '/tmp/vfs/capture.png');

      const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
        channel: channel,
      );
      final HostBridgeResult<String> result = await bridge.captureMedia(
        mediaKind: 'screenshot',
      );

      expect(result, isA<HostBridgeValue<String>>());
      expect((result as HostBridgeValue<String>).value, '/tmp/vfs/capture.png');
      expect(
        receivedCalls.single.method,
        StringConstants.methodDeviceCaptureMedia,
      );
      expect(receivedCalls.single.arguments, <String, Object?>{
        'media_kind': 'screenshot',
      });
    });

    test(
      'scheduleNotification forwards parameters and returns boolean',
      () async {
        setHandler((MethodCall call) async => true);

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<bool> result = await bridge.scheduleNotification(
          title: 'Reminder',
          body: 'Check model status',
          fireAtIso: '2026-09-20T20:00:00Z',
        );

        expect(result, isA<HostBridgeValue<bool>>());
        expect((result as HostBridgeValue<bool>).value, isTrue);
        expect(
          receivedCalls.single.method,
          StringConstants.methodDeviceScheduleNotification,
        );
        expect(receivedCalls.single.arguments, <String, Object?>{
          'title': 'Reminder',
          'body': 'Check model status',
          'fire_at_iso': '2026-09-20T20:00:00Z',
        });
      },
    );
  });

  group('FlutterHostDeviceBridge Failure Modes', () {
    test(
      'missing plugin surfaces as HostBridgeUnavailable.missingPlugin',
      () async {
        // Intentionally do not install a handler on the messenger
        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: MethodChannel('com.ferrislm.app/unregistered_channel'),
        );
        final HostBridgeResult<HostDeviceStatus> result =
            await bridge.getDeviceStatus();

        expect(result, isA<HostBridgeUnavailable<HostDeviceStatus>>());
        final HostBridgeUnavailable<HostDeviceStatus> unavail =
            result as HostBridgeUnavailable<HostDeviceStatus>;
        expect(unavail.reason, HostBridgeUnavailableReason.missingPlugin);
        expect(unavail.method, StringConstants.methodDeviceGetStatus);
      },
    );

    test(
      'null response surfaces as HostBridgeUnavailable.nullResponse',
      () async {
        setHandler((MethodCall call) async => null);

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<HostDeviceStatus> result =
            await bridge.getDeviceStatus();

        expect(result, isA<HostBridgeUnavailable<HostDeviceStatus>>());
        final HostBridgeUnavailable<HostDeviceStatus> unavail =
            result as HostBridgeUnavailable<HostDeviceStatus>;
        expect(unavail.reason, HostBridgeUnavailableReason.nullResponse);
      },
    );

    test(
      'malformed payload throws FormatException naming the offending field',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'battery_level_percent': 90,
            // missing 'is_charging'
            'is_low_power_mode': false,
            'network_type': 'wifi',
            'is_metered_connection': false,
            'free_storage_bytes': 1000,
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        expect(
          bridge.getDeviceStatus,
          throwsA(
            isA<FormatException>().having(
              (FormatException e) => e.message,
              'message',
              contains('is_charging'),
            ),
          ),
        );
      },
    );
  });

  group('FlutterHostDeviceBridge Termux Operations', () {
    test(
        'queryTermuxBridgeStatus invokes termux_bridge_status and decodes payload',
        () async {
      setHandler((MethodCall call) async => <String, Object?>{
            'installed': true,
            'run_command_permission_granted': true,
            'prefix_dir': '/data/data/com.termux/files/usr',
            'bin_dir': '/data/data/com.termux/files/usr/bin',
            'home_dir': '/data/data/com.termux/files/home',
            'apt_path': '/data/data/com.termux/files/usr/bin/apt',
            'pkg_path': '/data/data/com.termux/files/usr/bin/pkg',
            'bash_path': '/data/data/com.termux/files/usr/bin/bash',
            'prefix_accessible': true,
            'service_component': 'com.termux/com.termux.app.RunCommandService',
          });

      const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
        channel: channel,
      );
      final HostBridgeResult<TermuxBridgeStatus> result =
          await bridge.queryTermuxBridgeStatus();

      expect(result, isA<HostBridgeValue<TermuxBridgeStatus>>());
      final TermuxBridgeStatus status =
          (result as HostBridgeValue<TermuxBridgeStatus>).value;
      expect(status.installed, isTrue);
      expect(status.runCommandPermissionGranted, isTrue);
      expect(status.binDir, '/data/data/com.termux/files/usr/bin');
      expect(status.prefixAccessible, isTrue);
      expect(status.serviceComponent,
          'com.termux/com.termux.app.RunCommandService');

      expect(
        receivedCalls.single.method,
        StringConstants.methodTermuxBridgeStatus,
      );
    });

    test(
        'executeTermuxRunCommand invokes termux_run_command with parameters and decodes result',
        () async {
      setHandler((MethodCall call) async => <String, Object?>{
            'dispatched': true,
            'action': 'com.termux.RUN_COMMAND',
            'service_component': 'com.termux/com.termux.app.RunCommandService',
            'command_path': '/data/data/com.termux/files/usr/bin/bash',
            'arguments': <String>['-lc', 'apt-get update'],
            'workdir': '/data/data/com.termux/files/home',
            'background': true,
            'runner': 'app-shell',
            'stdout':
                'Hit:1 https://packages-cf.termux.dev/apt/termux-main stable InRelease\nDone',
            'stderr': '',
            'exit_code': 0,
            'err_code': 0,
            'error': '',
          });

      const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
        channel: channel,
      );
      final HostBridgeResult<TermuxRunCommandResult> result =
          await bridge.executeTermuxRunCommand(
        command: 'apt-get update',
        workdir: '/data/data/com.termux/files/home',
        background: true,
      );

      expect(result, isA<HostBridgeValue<TermuxRunCommandResult>>());
      final TermuxRunCommandResult runResult =
          (result as HostBridgeValue<TermuxRunCommandResult>).value;
      expect(runResult.dispatched, isTrue);
      expect(runResult.exitCode, 0);
      expect(runResult.stdout,
          contains('https://packages-cf.termux.dev/apt/termux-main'));

      expect(
        receivedCalls.single.method,
        StringConstants.methodTermuxRunCommand,
      );
      expect(receivedCalls.single.arguments, <String, Object?>{
        'command': 'apt-get update',
        'workdir': '/data/data/com.termux/files/home',
        'background': true,
      });
    });

    test(
      'drainShareSheetIntents invokes drain_share_sheet_intents and pollMobileEvents forwards drain_share_only',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'broadcast_events': const <Map<String, Object?>>[],
            'pending_ai_intents': const <Map<String, Object?>>[],
            'live_activities': const <Map<String, Object?>>[],
            'tainted': false,
          },
        );
        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );

        final HostBridgeResult<Map<Object?, Object?>> shareDrainRes =
            await bridge.drainShareSheetIntents();
        expect(shareDrainRes, isA<HostBridgeValue<Map<Object?, Object?>>>());
        expect(
          receivedCalls.single.method,
          StringConstants.methodDrainShareSheetIntents,
        );
        expect(receivedCalls.single.arguments, isNull);

        receivedCalls.clear();
        await bridge.pollMobileEvents(drain: true, drainShareOnly: true);
        expect(
          receivedCalls.single.method,
          StringConstants.methodMobileEventsPoll,
        );
        expect(receivedCalls.single.arguments, <String, Object?>{
          'drain': true,
          'drain_share_only': true,
        });
      },
    );
  });
}
