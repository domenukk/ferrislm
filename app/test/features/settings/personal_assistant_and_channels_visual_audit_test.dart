import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/channels_and_webhooks_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/heartbeat_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/memory_vault_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/skills_config_card.dart';
import 'package:ferrislm_app/src/rust/api/personal_assistant.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

Future<void> _loadRealFonts() async {
  TestWidgetsFlutterBinding.ensureInitialized();
  final File regularFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  );
  final File boldFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  );
  final File monoFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
  );
  if (!regularFile.existsSync()) {
    return;
  }
  final ByteData regularBytes = ByteData.sublistView(
    await regularFile.readAsBytes(),
  );
  final ByteData boldBytes = boldFile.existsSync()
      ? ByteData.sublistView(await boldFile.readAsBytes())
      : regularBytes;
  final ByteData monoBytes = monoFile.existsSync()
      ? ByteData.sublistView(await monoFile.readAsBytes())
      : regularBytes;

  for (final String family in <String>[
    'Roboto',
    'Inter',
    '.SF Pro Text',
    '.SF Pro Display',
    'sans-serif',
  ]) {
    final FontLoader loader = FontLoader(family)
      ..addFont(Future<ByteData>.value(regularBytes))
      ..addFont(Future<ByteData>.value(boldBytes));
    await loader.load();
  }
  for (final String monoFamily in <String>[
    'JetBrains Mono',
    'monospace',
    'Courier',
  ]) {
    final FontLoader monoLoader = FontLoader(monoFamily)
      ..addFont(Future<ByteData>.value(monoBytes));
    await monoLoader.load();
  }
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.pump(const Duration(milliseconds: 100));
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  late ui.Image image;
  late ByteData? byteData;
  await tester.runAsync(() async {
    image = await boundary.toImage(pixelRatio: 2.0);
    byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    final Directory dir = Directory(_kAuditDir);
    if (!dir.existsSync()) {
      await dir.create(recursive: true);
    }
    final File outFile = File('${dir.path}/$filename');
    await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
    image.dispose();
  });
}

void main() {
  setUpAll(() async {
    await _loadRealFonts();
  });

  setUp(() {
    resetPersonalAssistantInMemoryStateForTests();
  });

  tearDown(() {
    resetPersonalAssistantInMemoryStateForTests();
  });

  const Map<String, Size> viewports = <String, Size>{
    'desktop': Size(1280, 1250),
    'tablet': Size(768, 1300),
    'phone': Size(390, 1950),
    'ultra_narrow': Size(320, 2150),
  };

  for (final MapEntry<String, Size> entry in viewports.entries) {
    final String vpName = entry.key;
    final Size vpSize = entry.value;

    testWidgets(
      'MemoryVaultCard & HeartbeatConfigCard visual audit ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: boundaryKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const MemoryVaultCard(),
                        const SizedBox(height: 16),
                        HeartbeatConfigCard(
                          initialConfig: const HeartbeatConfigDto(
                            enabled: true,
                            intervalSecs: 1800,
                            checklistPath: '.flm/HEARTBEAT.md',
                            gatekeeperScript: '.flm/heartbeat.py',
                            targetConversationId: 'main',
                            quietHoursUtc: '22:00-07:00',
                          ),
                          initialReceipt: const HeartbeatTickReceiptDto(
                            stageExecuted: 'stage0_monty_python',
                            action: 'wake',
                            inboxNotified: true,
                            wakeReason:
                                'CI build failed on branch main (3 failing tests in crates/flm-runtime)',
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Trigger a persona save to show the status note next to/below the Save button
        await tester.tap(find.byKey(MemoryVaultCard.savePersonaButtonKey));
        await tester.pumpAndSettle();

        await _capturePng(
          tester,
          boundaryKey,
          'assistant_memory_and_heartbeat_$vpName.png',
        );

        expect(tester.takeException(), isNull);
        expect(find.byKey(MemoryVaultCard.cardKey), findsOneWidget);
        expect(find.byKey(HeartbeatConfigCard.cardKey), findsOneWidget);
        expect(find.byKey(MemoryVaultCard.statusNoteKey), findsOneWidget);
      },
    );

    testWidgets(
      'SkillsConfigCard & ChannelsAndWebhooksCard visual audit ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: boundaryKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const SkillsConfigCard(
                          initialSkills: <SkillAuditEntryDto>[
                            SkillAuditEntryDto(
                              name: 'git-commit-audit',
                              description:
                                  'Audits staged diffs for accidental secret leaks and lint hygiene.',
                              scope: 'workspace',
                              tokenCount: 16,
                              eligible: true,
                              unmetReasons: <String>[],
                            ),
                            SkillAuditEntryDto(
                              name: 'cuttlefish-android-vulkan-profiler',
                              description:
                                  'Profiles ARM64 Cuttlefish Vulkan compute dispatches over ADB.',
                              scope: 'global',
                              tokenCount: 142,
                              eligible: false,
                              unmetReasons: <String>[
                                'missing binary `adb` in PATH',
                                'missing env `ANDROID_SERIAL`',
                              ],
                            ),
                          ],
                        ),
                        const SizedBox(height: 16),
                        const ChannelsAndWebhooksCard(),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Trigger fail-closed error on Telegram + add a webhook endpoint so both states are visible
        await tester.tap(
          find.byKey(
            ChannelsAndWebhooksCard.channelEnabledSwitchKey('telegram'),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(ChannelsAndWebhooksCard.newHookIdFieldKey),
          'github_ci_release_gate',
        );
        await tester.enterText(
          find.byKey(ChannelsAndWebhooksCard.newHookSecretFieldKey),
          'GITHUB_WEBHOOK_HMAC_SECRET',
        );
        await tester.tap(
          find.byKey(ChannelsAndWebhooksCard.addWebhookButtonKey),
        );
        await tester.pumpAndSettle();

        await _capturePng(
          tester,
          boundaryKey,
          'skills_and_channels_webhooks_$vpName.png',
        );

        expect(tester.takeException(), isNull);
        expect(find.byKey(SkillsConfigCard.cardKey), findsOneWidget);
        expect(find.byKey(ChannelsAndWebhooksCard.cardKey), findsOneWidget);
        expect(find.textContaining('Bad state:'), findsNothing);
        expect(
          find.text(
            'channels.telegram.allowed_sender_ids must not be empty when enabled=true (closed-by-default security policy)',
          ),
          findsOneWidget,
        );
        expect(
          find.byKey(
            ChannelsAndWebhooksCard.webhookTileKey('github_ci_release_gate'),
          ),
          findsOneWidget,
        );
      },
    );
  }
}
