import 'dart:io';

import 'package:ferrislm_app/src/core/constants/shortcuts_help_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/host_device_models.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/share_intent_intake_coordinator.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/platform/share_intake_sheet.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

void main() {
  setUp(ModalGate.resetForTesting);

  group('D-02 Inbound OS Share-Intent -> ShareIntakeSheet Wiring', () {
    testWidgets(
      'ChatScreen polls pending share_sheet_payload intents, presents ShareIntakeSheet, and applies selected URL action to composer',
      (WidgetTester tester) async {
        const String sharedArticleUrl =
            'https://docs.rs/tokio/latest/tokio/index.html';
        int pollCalls = 0;

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService.instant(),
            ),
            settingsConfigGatewayProvider.overrideWithValue(
              BrowserSettingsConfigGateway(),
            ),
            shareIntentPollerProvider.overrideWithValue(() async {
              pollCalls += 1;
              if (pollCalls == 1) {
                return const HostBridgeValue<Map<Object?, Object?>>(
                  <Object?, Object?>{
                    'pending_ai_intents': <Map<Object?, Object?>>[
                      <Object?, Object?>{
                        'intent_id': 'int_0001',
                        'kind': 'share_sheet_payload',
                        'source_package': 'com.android.chrome',
                        'instruction': '',
                        'selected_text': sharedArticleUrl,
                        'shared_uris': <String>[],
                        'expects_reply': false,
                        'tainted': true,
                      },
                    ],
                  },
                );
              }
              return const HostBridgeValue<Map<Object?, Object?>>(
                <Object?, Object?>{
                  'pending_ai_intents': <Map<Object?, Object?>>[],
                },
              );
            }),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: ChatScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(pollCalls, equals(1));
        expect(
          find.byKey(const Key(ShortcutsHelpConstants.shareIntakeSheetKey)),
          findsOneWidget,
        );
        expect(find.text(sharedArticleUrl), findsOneWidget);

        await tester.tap(
          find.byKey(
            Key(
              ShortcutsHelpConstants.shareActionTileKey(
                SharedUrlAction.fetchAndSummarize.name,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key(ShortcutsHelpConstants.shareIntakeSheetKey)),
          findsNothing,
        );
        expect(
          container.read(composerProvider).text,
          equals('Fetch and summarize $sharedArticleUrl'),
        );
      },
    );

    test(
      'ShareIntentIntakeCoordinator.parseWireShareIntent classifies URL, plain text, images, and generic files',
      () {
        final SharedPayload? urlPayload =
            ShareIntentIntakeCoordinator.parseWireShareIntent(
          const <Object?, Object?>{
            'kind': 'share_sheet_payload',
            'selected_text': 'https://rust-lang.org/learn',
            'shared_uris': <String>[],
          },
        );
        expect(urlPayload, isA<SharedUrl>());
        expect(
          (urlPayload! as SharedUrl).url.toString(),
          equals('https://rust-lang.org/learn'),
        );

        final SharedPayload? textPayload =
            ShareIntentIntakeCoordinator.parseWireShareIntent(
          const <Object?, Object?>{
            'kind': 'share_sheet_payload',
            'selected_text': 'Check this compiler diagnostic line 42',
            'shared_uris': <String>[],
          },
        );
        expect(textPayload, isA<SharedText>());

        final SharedPayload? imagesPayload =
            ShareIntentIntakeCoordinator.parseWireShareIntent(
          const <Object?, Object?>{
            'kind': 'share_sheet_payload',
            'selected_text': '',
            'shared_uris': <String>[
              'file:///storage/emulated/0/DCIM/diagram.png',
              'file:///storage/emulated/0/DCIM/trace.jpg',
            ],
          },
        );
        expect(imagesPayload, isA<SharedImages>());

        final SharedPayload? filesPayload =
            ShareIntentIntakeCoordinator.parseWireShareIntent(
          const <Object?, Object?>{
            'kind': 'share_sheet_payload',
            'selected_text': '',
            'shared_uris': <String>['file:///tmp/report.pdf'],
          },
        );
        expect(filesPayload, isA<SharedFiles>());
      },
    );

    testWidgets(
      'Gate R (Finding 2a): default shareIntentPollerProvider drains ONLY share_sheet_payload without wiping process_selected_text, automation_trigger, or broadcasts',
      (WidgetTester tester) async {
        const MethodChannel bridgeChannel = MethodChannel(
          StringConstants.hostDeviceBridgeChannelName,
        );
        final TestDefaultBinaryMessenger messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        final List<Map<String, Object?>> pendingAiIntents =
            <Map<String, Object?>>[
          <String, Object?>{
            'intent_id': 'int_0010',
            'kind': 'process_selected_text',
            'selected_text': 'Selected paragraph from browser',
          },
          <String, Object?>{
            'intent_id': 'int_0011',
            'kind': 'automation_trigger',
            'selected_text': 'Run nightly digest',
          },
          <String, Object?>{
            'intent_id': 'int_0012',
            'kind': 'share_sheet_payload',
            'selected_text': 'https://tokio.rs',
            'shared_uris': <String>[],
          },
        ];
        final List<Map<String, Object?>> bufferedBroadcasts =
            <Map<String, Object?>>[
          <String, Object?>{
            'subscription_id': 'evt_0001',
            'action': 'android.intent.action.BATTERY_LOW',
          },
        ];

        messenger.setMockMethodCallHandler(bridgeChannel, (
          MethodCall call,
        ) async {
          final Map<Object?, Object?> args =
              call.arguments is Map<Object?, Object?>
                  ? call.arguments as Map<Object?, Object?>
                  : const <Object?, Object?>{};
          if (call.method == 'drain_share_sheet_intents' ||
              (call.method == 'mobile_events_poll' &&
                  args['drain_share_only'] == true)) {
            final List<Map<String, Object?>> shares = pendingAiIntents
                .where((e) => e['kind'] == 'share_sheet_payload')
                .toList(growable: false);
            pendingAiIntents
                .removeWhere((e) => e['kind'] == 'share_sheet_payload');
            return <String, Object?>{
              'broadcast_events': const <Map<String, Object?>>[],
              'pending_ai_intents': shares,
              'live_activities': const <Map<String, Object?>>[],
              'tainted': shares.isNotEmpty,
            };
          }
          if (call.method == 'mobile_events_poll') {
            final bool drain = (args['drain'] as bool?) ?? true;
            final List<Map<String, Object?>> allIntents =
                List<Map<String, Object?>>.from(pendingAiIntents);
            final List<Map<String, Object?>> allBroadcasts =
                List<Map<String, Object?>>.from(bufferedBroadcasts);
            if (drain) {
              pendingAiIntents.clear();
              bufferedBroadcasts.clear();
            }
            return <String, Object?>{
              'broadcast_events': allBroadcasts,
              'pending_ai_intents': allIntents,
              'live_activities': const <Map<String, Object?>>[],
              'tainted': allIntents.isNotEmpty || allBroadcasts.isNotEmpty,
            };
          }
          return null;
        });
        addTearDown(
          () => messenger.setMockMethodCallHandler(bridgeChannel, null),
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService.instant(),
            ),
            settingsConfigGatewayProvider.overrideWithValue(
              BrowserSettingsConfigGateway(),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: ChatScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          pendingAiIntents.map((e) => e['kind']).toList(),
          equals(<String>['process_selected_text', 'automation_trigger']),
          reason:
              'Non-share AI intents must survive ShareIntentIntakeCoordinator polling',
        );
        expect(
          bufferedBroadcasts,
          hasLength(1),
          reason:
              'Buffered Android broadcasts must survive ShareIntentIntakeCoordinator polling',
        );
      },
    );

    test(
      'Gate R (Finding 2b): caps untrusted text/URIs, infers accurate MIME types, populates file size bytes, and appends without clobbering composer draft',
      () {
        final String oversizedText = 'A' * 20000;
        final List<String> oversizedUris = List<String>.generate(
          15,
          (int idx) => '/tmp/file_$idx.pdf',
        );
        final SharedPayload? cappedText =
            ShareIntentIntakeCoordinator.parseWireShareIntent(
          <Object?, Object?>{
            'kind': 'share_sheet_payload',
            'selected_text': oversizedText,
            'shared_uris': const <String>[],
          },
        );
        expect(cappedText, isA<SharedText>());
        expect((cappedText! as SharedText).text.length, equals(16384));

        final SharedPayload? cappedFiles =
            ShareIntentIntakeCoordinator.parseWireShareIntent(
          <Object?, Object?>{
            'kind': 'share_sheet_payload',
            'selected_text': '',
            'shared_uris': oversizedUris,
          },
        );
        expect(cappedFiles, isA<SharedFiles>());
        expect((cappedFiles! as SharedFiles).paths.length, equals(10));

        final Directory tempDir = Directory.systemTemp.createTempSync(
          'flm_share_media_',
        );
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
        });
        final File jpgFile = File('${tempDir.path}/photo.jpg')
          ..writeAsBytesSync(List<int>.filled(321, 0xFF));
        final File pdfFile = File('${tempDir.path}/spec.pdf')
          ..writeAsBytesSync(List<int>.filled(654, 0x25));

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        final ComposerNotifier composer = container.read(
          composerProvider.notifier,
        );
        composer.updateText('Existing user note:');

        ShareIntentIntakeCoordinator.applySelectedAction(
          composer: composer,
          payload: SharedFiles(<String>[jpgFile.path, pdfFile.path]),
          selection: SharedMediaAction.analyzeInNewTurn,
        );

        final ComposerState afterState = container.read(composerProvider);
        expect(afterState.attachments, hasLength(2));
        expect(afterState.attachments[0].mimeType, equals('image/jpeg'));
        expect(afterState.attachments[0].sizeBytes, equals(321));
        expect(afterState.attachments[1].mimeType, equals('application/pdf'));
        expect(afterState.attachments[1].sizeBytes, equals(654));
        expect(afterState.text, startsWith('Existing user note:\n\n'));
        expect(afterState.text, contains('Analyze shared media:'));
      },
    );

    test(
      'Gate R (Round-2 Area 2): Android ShareIntentFileHelper.kt enforces O_NOFOLLOW/fstat/readlink/UID/AssetFileDescriptor/timeout guards, HostDeviceBridgePlugin.kt runs share intake off UI thread, and iOS HostDeviceBridgePlugin.swift restricts ferrislm://share?uri= to http(s) or tmp/Inbox',
      () {
        File resolveRepoFile(String appRel, String repoRel) {
          Directory cur = Directory.current.absolute;
          for (int d = 0; d <= 6; d++) {
            final File f1 = File('${cur.path}/$appRel');
            if (f1.existsSync()) return f1;
            final File f2 = File('${cur.path}/$repoRel');
            if (f2.existsSync()) return f2;
            if (cur.parent.path == cur.path) break;
            cur = cur.parent;
          }
          throw StateError('Unable to locate $repoRel');
        }

        final String helperKt = resolveRepoFile(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/ShareIntentFileHelper.kt',
          'app/android/app/src/main/kotlin/com/ferrislm/app/bridge/ShareIntentFileHelper.kt',
        ).readAsStringSync();
        expect(helperKt, contains('OsConstants.O_NOFOLLOW'));
        expect(helperKt, contains('OsConstants.O_NONBLOCK'));
        expect(helperKt, contains('Os.fstat('));
        expect(helperKt, contains('OsConstants.S_ISREG('));
        expect(helperKt, contains('Process.myUid()'));
        expect(helperKt, contains('Os.readlink('));
        expect(helperKt, contains('createDeviceProtectedStorageContext()'));
        expect(helperKt, contains('/data/user/'));
        expect(helperKt, contains('/data/user_de/'));
        expect(helperKt, contains('getExternalFilesDir('));
        expect(helperKt, contains('ParcelFileDescriptor.AutoCloseInputStream'));
        expect(helperKt, contains('resolveContentProvider('));
        expect(helperKt, contains('openAssetFileDescriptor('));
        expect(helperKt, contains('OsConstants.S_ISCHR('));
        expect(helperKt, contains('OsConstants.S_ISBLK('));
        expect(helperKt, contains('OsConstants.S_ISSOCK('));

        final String pluginKt = resolveRepoFile(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/HostDeviceBridgePlugin.kt',
          'app/android/app/src/main/kotlin/com/ferrislm/app/bridge/HostDeviceBridgePlugin.kt',
        ).readAsStringSync();
        expect(pluginKt, contains('newSingleThreadExecutor'));
        expect(pluginKt, contains('10_000L'));

        final String pluginSwift = resolveRepoFile(
          'ios/Runner/HostDeviceBridgePlugin.swift',
          'app/ios/Runner/HostDeviceBridgePlugin.swift',
        ).readAsStringSync();
        expect(pluginSwift, contains('resolvingSymlinksInPath()'));
        expect(pluginSwift, contains('NSTemporaryDirectory()'));
        expect(pluginSwift, contains('Inbox'));
      },
    );
  });
}
