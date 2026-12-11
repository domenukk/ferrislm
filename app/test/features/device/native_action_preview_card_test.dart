import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/host_device_bridge.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/stalled_runs_banner_card.dart';
import 'package:ferrislm_app/src/features/device/native_action_preview_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/inference_speed_pill.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/command_approval_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_visualization_cards.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('NativeActionPreviewCard & HostDeviceBridge (L65.2, L65.6)', () {
    testWidgets(
      'NativeActionPreviewCard edits and confirms calendar event payload',
      (WidgetTester tester) async {
        NativeActionDraftPayload? confirmed;
        bool cancelled = false;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: NativeActionPreviewCard(
                initialPayload: const NativeActionDraftPayload(
                  actionType: NativeActionType.calendarCreate,
                  title: 'Design Sync',
                  location: 'Room 402',
                  startTimeIso: '2026-09-18T10:00:00Z',
                  endTimeIso: '2026-09-18T10:30:00Z',
                  attendees: 'alice@example.com',
                ),
                onConfirm: (NativeActionDraftPayload payload) {
                  confirmed = payload;
                },
                onCancel: () {
                  cancelled = true;
                },
              ),
            ),
          ),
        );

        expect(find.text('Confirm Calendar Event'), findsOneWidget);
        expect(find.text('Confirm & Create'), findsOneWidget);

        await tester.enterText(
          find.byKey(const Key('native_action_title_field')),
          'Updated Architecture Review',
        );
        await tester.tap(find.byKey(const Key('native_action_confirm_button')));
        await tester.pump();

        expect(cancelled, isFalse);
        expect(confirmed, isNotNull);
        expect(confirmed!.title, equals('Updated Architecture Review'));
        expect(confirmed!.location, equals('Room 402'));
      },
    );

    testWidgets(
      'NativeActionPreviewCard edits outbound app intent and handles cancel',
      (WidgetTester tester) async {
        NativeActionDraftPayload? confirmed;
        bool cancelled = false;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: NativeActionPreviewCard(
                initialPayload: const NativeActionDraftPayload(
                  actionType: NativeActionType.appIntent,
                  intentUri: 'mailto:bob@example.com',
                  recipient: 'bob@example.com',
                  subject: 'Release Notes',
                  body: 'Draft release summary',
                ),
                onConfirm: (NativeActionDraftPayload payload) {
                  confirmed = payload;
                },
                onCancel: () {
                  cancelled = true;
                },
              ),
            ),
          ),
        );

        expect(find.text('Confirm External Action'), findsOneWidget);
        expect(find.text('Open in App'), findsOneWidget);

        await tester.enterText(
          find.byKey(const Key('native_action_subject_field')),
          'Final Release Notes',
        );
        await tester.tap(find.byKey(const Key('native_action_confirm_button')));
        await tester.pump();

        expect(confirmed, isNotNull);
        expect(confirmed!.subject, equals('Final Release Notes'));

        await tester.tap(find.byKey(const Key('native_action_cancel_button')));
        await tester.pump();
        expect(cancelled, isTrue);
      },
    );

    testWidgets(
      'NativeActionPreviewCard preserves in-progress user edits across parent rebuilds with equal payload',
      (WidgetTester tester) async {
        NativeActionDraftPayload? confirmed;

        Widget buildHost(int rebuildCounter) {
          return MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  Text('Rebuild #$rebuildCounter'),
                  NativeActionPreviewCard(
                    // Non-const instance created on each parent build with identical fields.
                    initialPayload: NativeActionDraftPayload(
                      actionType: NativeActionType.appIntent,
                      intentUri: 'mailto:bob@example.com',
                      recipient: 'bob@example.com',
                      subject: 'Initial Subject',
                      body: 'Initial Body',
                    ),
                    onConfirm: (NativeActionDraftPayload payload) {
                      confirmed = payload;
                    },
                    onCancel: () {},
                  ),
                ],
              ),
            ),
          );
        }

        await tester.pumpWidget(buildHost(1));

        // Badge shows scheme 'MAILTO' while recipient is non-empty.
        expect(find.text('MAILTO'), findsOneWidget);

        // User edits subject and clears recipient.
        await tester.enterText(
          find.byKey(const Key('native_action_subject_field')),
          'Edited Subject surviving rebuild',
        );
        await tester.enterText(
          find.byKey(const Key('native_action_recipient_field')),
          '',
        );
        await tester.pump();

        // Clearing recipient updates the URI badge to show the full intentUri.
        expect(find.text('mailto:bob@example.com'), findsOneWidget);

        // Trigger a parent rebuild with an equal NativeActionDraftPayload.
        await tester.pumpWidget(buildHost(2));
        expect(find.text('Rebuild #2'), findsOneWidget);

        await tester.tap(find.byKey(const Key('native_action_confirm_button')));
        await tester.pump();

        expect(confirmed, isNotNull);
        expect(confirmed!.subject, equals('Edited Subject surviving rebuild'));
        expect(confirmed!.recipient, isEmpty);
      },
    );

    testWidgets(
      'ApprovalBar renders NativeActionPreviewCard for canonical calendar_create and external_intent tools',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Column(
                    children: <Widget>[
                      ApprovalBar(
                        request: const ToolApprovalRequest(
                          id: 'req-cal',
                          toolName: 'calendar_create',
                          formattedArgs:
                              '{"title":"Architecture Sync","location":"Room 101","start_time":"2026-10-16T09:00:00Z","end_time":"2026-10-16T10:00:00Z","attendees":["alice@example.com","bob@example.com"]}',
                          provenanceTurnId: 'turn_1',
                        ),
                        onDecision: (_) {},
                      ),
                      ApprovalBar(
                        request: const ToolApprovalRequest(
                          id: 'req-intent',
                          toolName: 'external_intent',
                          formattedArgs:
                              '{"target_uri":"mailto:ops@example.com","recipient":"ops@example.com","subject":"Status","body":"All green"}',
                          provenanceTurnId: 'turn_2',
                        ),
                        onDecision: (_) {},
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );

        expect(find.byType(NativeActionPreviewCard), findsNWidgets(2));
        expect(find.text('alice@example.com, bob@example.com'), findsOneWidget);
        expect(find.text('MAILTO'), findsOneWidget);
      },
    );

    test(
      'FlutterHostDeviceBridge reports a typed unavailability without a plugin',
      () async {
        const bridge = FlutterHostDeviceBridge();
        const HostCalendarEvent draft = HostCalendarEvent(
          id: 'evt-1',
          title: 'Sprint Planning',
          startIso: '2026-09-18T09:00:00Z',
          endIso: '2026-09-18T10:00:00Z',
        );
        final List<HostBridgeResult<Object>> results =
            <HostBridgeResult<Object>>[
          await bridge.getDeviceStatus(),
          await bridge.createCalendarEvent(draft),
          await bridge.listCalendarEvents(
            startIso: draft.startIso,
            endIso: draft.endIso,
          ),
          await bridge.searchContacts('ada'),
          await bridge.getLocation(),
          await bridge.openAppIntent(uri: 'mailto:ada@example.invalid'),
          await bridge.captureMedia(mediaKind: 'photo'),
          await bridge.scheduleNotification(title: 't', body: 'b'),
        ];
        for (final HostBridgeResult<Object> result in results) {
          expect(result, isA<HostBridgeUnavailable<Object>>());
          expect(
            (result as HostBridgeUnavailable<Object>).reason,
            HostBridgeUnavailableReason.missingPlugin,
          );
        }
      },
    );

    test(
        'FlutterHostDeviceBridge maps Boolean and null host answers to typed results',
        () async {
      const MethodChannel channel = MethodChannel('ferrislm/host_device.test');
      const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
        channel: channel,
      );
      final TestDefaultBinaryMessenger messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

      messenger.setMockMethodCallHandler(channel, (MethodCall call) async {
        return switch (call.method) {
          StringConstants.methodAppOpenIntent => true,
          StringConstants.methodDeviceScheduleNotification => false,
          _ => null,
        };
      });

      final HostBridgeResult<bool> launched = await bridge.openAppIntent(
        uri: 'tel:+123',
      );
      expect(launched, isA<HostBridgeValue<bool>>());
      expect((launched as HostBridgeValue<bool>).value, isTrue);

      final HostBridgeResult<bool> scheduled =
          await bridge.scheduleNotification(title: 't', body: 'b');
      expect(scheduled, isA<HostBridgeValue<bool>>());
      expect((scheduled as HostBridgeValue<bool>).value, isFalse);

      final HostBridgeResult<HostDeviceStatus> status =
          await bridge.getDeviceStatus();
      expect(status, isA<HostBridgeUnavailable<HostDeviceStatus>>());
      expect(
        (status as HostBridgeUnavailable<HostDeviceStatus>).reason,
        HostBridgeUnavailableReason.nullResponse,
      );
    });

    test(
      'HostCalendarEvent.fromMap requires id, title, start_iso, end_iso',
      () {
        final HostCalendarEvent event = HostCalendarEvent.fromMap(
          <Object?, Object?>{
            HostCalendarEvent.idKey: 'evt-9',
            HostCalendarEvent.titleKey: 'Retro',
            HostCalendarEvent.startIsoKey: '2026-09-18T09:00:00Z',
            HostCalendarEvent.endIsoKey: '2026-09-18T10:00:00Z',
            HostCalendarEvent.attendeesKey: <Object?>['a@x', 'b@x'],
          },
        );
        expect(event.id, 'evt-9');
        expect(event.location, isNull);
        expect(event.attendees, <String>['a@x', 'b@x']);

        expect(
          () => HostCalendarEvent.fromMap(<Object?, Object?>{
            HostCalendarEvent.idKey: 'evt-9',
            HostCalendarEvent.titleKey: 'Retro',
            HostCalendarEvent.startIsoKey: '2026-09-18T09:00:00Z',
          }),
          throwsA(
            isA<FormatException>().having(
              (FormatException e) => e.message,
              'message',
              contains(HostCalendarEvent.endIsoKey),
            ),
          ),
        );
      },
    );

    test('HostGeoCoordinates.fromMap never fabricates a 0,0 fix', () {
      final HostGeoCoordinates fix = HostGeoCoordinates.fromMap(
        <Object?, Object?>{
          HostGeoCoordinates.latitudeKey: 48.1,
          HostGeoCoordinates.longitudeKey: 11,
          HostGeoCoordinates.accuracyMetersKey: 12.5,
          HostGeoCoordinates.localityKey: 'Munich',
        },
      );
      expect(fix.longitude, 11.0);
      expect(fix.locality, 'Munich');

      expect(
        () => HostGeoCoordinates.fromMap(<Object?, Object?>{
          HostGeoCoordinates.longitudeKey: 11.0,
          HostGeoCoordinates.accuracyMetersKey: 12.5,
        }),
        throwsA(
          isA<FormatException>().having(
            (FormatException e) => e.message,
            'message',
            contains(HostGeoCoordinates.latitudeKey),
          ),
        ),
      );
    });

    test('HostDeviceStatus.fromMap decodes a complete payload', () {
      final HostDeviceStatus status = HostDeviceStatus.fromMap(
        <Object?, Object?>{
          HostDeviceStatus.batteryLevelPercentKey: 57,
          HostDeviceStatus.isChargingKey: false,
          HostDeviceStatus.isLowPowerModeKey: true,
          HostDeviceStatus.networkTypeKey: 'cellular_5g',
          HostDeviceStatus.isMeteredConnectionKey: true,
          HostDeviceStatus.freeStorageBytesKey: 1024,
        },
      );
      expect(status.batteryLevelPercent, 57);
      expect(status.isCharging, isFalse);
      expect(status.isLowPowerMode, isTrue);
      expect(status.networkType, 'cellular_5g');
      expect(status.isMeteredConnection, isTrue);
      expect(status.freeStorageBytes, 1024);
    });

    test('HostDeviceStatus.fromMap rejects a payload missing is_charging', () {
      expect(
        () => HostDeviceStatus.fromMap(<Object?, Object?>{
          HostDeviceStatus.batteryLevelPercentKey: 57,
          HostDeviceStatus.isLowPowerModeKey: false,
          HostDeviceStatus.networkTypeKey: 'wifi',
          HostDeviceStatus.isMeteredConnectionKey: false,
          HostDeviceStatus.freeStorageBytesKey: 0,
        }),
        throwsA(
          isA<FormatException>().having(
            (FormatException e) => e.message,
            'message',
            contains(HostDeviceStatus.isChargingKey),
          ),
        ),
      );
    });

    test('HostDeviceStatus.fromMap rejects a mistyped is_charging', () {
      expect(
        () => HostDeviceStatus.fromMap(<Object?, Object?>{
          HostDeviceStatus.batteryLevelPercentKey: 57,
          HostDeviceStatus.isChargingKey: 'yes',
          HostDeviceStatus.isLowPowerModeKey: false,
          HostDeviceStatus.networkTypeKey: 'wifi',
          HostDeviceStatus.isMeteredConnectionKey: false,
          HostDeviceStatus.freeStorageBytesKey: 0,
        }),
        throwsA(
          isA<FormatException>().having(
            (FormatException e) => e.message,
            'message',
            contains(HostDeviceStatus.isChargingKey),
          ),
        ),
      );
    });
  });

  group(
    'Chat & Studio UI Widgets (L46.3, L46.4, L47, L50.2, L53.4, L53.5)',
    () {
      testWidgets('InferenceSpeedPill formats live tok/s and TTFT', (
        WidgetTester tester,
      ) async {
        const telemetry = InferenceTelemetryEvent(
          prefillTokensPerSec: 185.0,
          timeToFirstTokenMs: 120.0,
          decodeTokensPerSec: 42.5,
          msPerToken: 23.5,
          vramUsedBytes: 512 * 1024 * 1024,
          ramUsedBytes: 256 * 1024 * 1024,
          expertCacheHitRate: 0.94,
          backendLabel: 'WebGPU',
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(body: InferenceSpeedPill(telemetry: telemetry)),
          ),
        );

        expect(find.textContaining('42.5 tok/s'), findsOneWidget);
        expect(find.textContaining('WebGPU'), findsOneWidget);
      });

      testWidgets(
        'InferenceSpeedPill formats unknown rather than placeholder when unmeasured (L67.7.4)',
        (WidgetTester tester) async {
          const telemetry = InferenceTelemetryEvent(
            prefillTokensPerSec: 0.0,
            timeToFirstTokenMs: 0.0,
            decodeTokensPerSec: 0.0,
            msPerToken: 0.0,
            vramUsedBytes: 0,
            ramUsedBytes: 0,
            expertCacheHitRate: null,
            backendLabel: 'WebGPU',
          );

          await tester.pumpWidget(
            const MaterialApp(
              home: Scaffold(body: InferenceSpeedPill(telemetry: telemetry)),
            ),
          );

          expect(find.textContaining('unknown'), findsWidgets);
          expect(find.textContaining('0.0 tok/s'), findsNothing);
          expect(find.textContaining('TTFT 0ms'), findsNothing);
        },
      );

      testWidgets(
        'CodeFilePreviewCard, DiffViewerCard, and SubagentTreeCard render',
        (WidgetTester tester) async {
          bool reverted = false;
          String? stoppedId;

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Column(
                    children: <Widget>[
                      const CodeFilePreviewCard(
                        filePath: 'src/main.rs',
                        lines: <String>[
                          'fn main() {',
                          '  println!("hi");',
                          '}',
                        ],
                      ),
                      DiffViewerCard(
                        filePath: 'src/lib.rs',
                        lines: const <DiffViewerLineItem>[
                          DiffViewerLineItem(
                            kind: DiffLineVisualKind.removed,
                            text: 'old',
                          ),
                          DiffViewerLineItem(
                            kind: DiffLineVisualKind.added,
                            text: 'new',
                          ),
                        ],
                        onRevert: () {
                          reverted = true;
                        },
                      ),
                      SubagentTreeCard(
                        parentRunId: 'parent-1',
                        nodes: const <SubagentTreeNodeItem>[
                          SubagentTreeNodeItem(
                            subagentId: 'sub-1',
                            role: 'Implementer',
                            statusBadge: 'Running',
                            tokensPerSec: 38.4,
                          ),
                        ],
                        onStopSubagent: (String id) {
                          stoppedId = id;
                        },
                      ),
                    ],
                  ),
                ),
              ),
            ),
          );

          await tester.tap(find.text('Revert Change'));
          await tester.tap(find.text('Stop'));
          await tester.pump();

          expect(reverted, isTrue);
          expect(stoppedId, equals('sub-1'));
        },
      );

      testWidgets(
        'CommandApprovalCard, StalledRunsBannerCard, and WorkspaceExplorerPane interact',
        (WidgetTester tester) async {
          CommandApprovalDecision? approvalDecision;
          bool resumedAll = false;

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Column(
                    children: <Widget>[
                      CommandApprovalCard(
                        command: 'cargo test --workspace',
                        workingDirectory: '/workspace',
                        onDecision: (CommandApprovalDecision decision) {
                          approvalDecision = decision;
                        },
                      ),
                      StalledRunsBannerCard(
                        stalledRuns: const <StalledRunBannerItem>[
                          StalledRunBannerItem(
                            runId: 'run-1',
                            conversationTitle: 'Refactor parser',
                            lifecycleState: 'SuspendedByOsBackground',
                          ),
                        ],
                        onResumeAll: () {
                          resumedAll = true;
                        },
                      ),
                    ],
                  ),
                ),
              ),
            ),
          );

          await tester.tap(find.text('Allow Session'));
          await tester.tap(
            find.textContaining(StringConstants.resumeAllStalledChats),
          );
          await tester.pump();

          expect(
            approvalDecision,
            equals(CommandApprovalDecision.allowSession),
          );
          expect(resumedAll, isTrue);
        },
      );

      testWidgets('OnboardingWizardModal selects pathway and completes setup', (
        WidgetTester tester,
      ) async {
        OnboardingPathway? chosenPathway;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: OnboardingWizardModal(
                onComplete:
                    (OnboardingPathway pathway, String modelOrEndpoint) {
                  chosenPathway = pathway;
                },
              ),
            ),
          ),
        );

        final downloadBtn = find.byKey(
          const Key('onboarding_download_edge0_8b'),
        );
        await tester.ensureVisible(downloadBtn);
        await tester.tap(downloadBtn);
        await tester.pumpAndSettle();

        await tester.ensureVisible(find.text('Start Chatting'));
        await tester.tap(find.text('Start Chatting'));
        await tester.pump();
        expect(chosenPathway, equals(OnboardingPathway.officialModels));
      });
    },
  );
}
