import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/agent_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/tts_models.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/stalled_runs_banner_card.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/presentation/adapters_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/presentation/policy_settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/security_permissions_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/tune_assistant_sheet.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/allowed_models_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/autoresume_policy_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/config_load_state_banner.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/default_session_mode_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/tts_response_mode_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_load_state.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart' show ModelStatus;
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
    'JetBrainsMono',
    'monospace',
    'Courier',
  ]) {
    final FontLoader loader = FontLoader(monoFamily)
      ..addFont(Future<ByteData>.value(monoBytes));
    await loader.load();
  }
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  await tester.pump(const Duration(milliseconds: 100));
  final RenderRepaintBoundary boundary =
      repaintKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? byteData = await image.toByteData(
      format: ui.ImageByteFormat.png,
    );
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

  testWidgets(
    'Visual audit of ConfigLoadStateBanner, AllowedModelsCard, AutoresumePolicyCard, DefaultSessionModeCard, TtsResponseModeCard, and BackendPicker across desktop, tablet, phone, and ultra-narrow viewports',
    (WidgetTester tester) async {
      final List<(String, double, double)> viewports =
          <(String, double, double)>[
        ('desktop', 1280, 1950),
        ('tablet', 800, 2050),
        ('phone', 390, 2350),
        ('ultra_narrow', 320, 2550),
      ];

      const List<ModelItem> sampleModels = <ModelItem>[
        ModelItem(
          id: 'edge0-35b-a3b-q4k',
          name: 'Edge0-35B-A3B (Q4_K)',
          description: 'Class S Streamed MoE • 3.0B active / 35B total',
          sizeBytes: 19250000000,
          status: ModelStatus.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: true,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        ),
        ModelItem(
          id: 'qwen2.5-omni-7b-q4',
          name: 'Qwen2.5-Omni-7B (Int4)',
          description: 'Omni-modal Vision + Audio + Text • Resident',
          sizeBytes: 4200000000,
          status: ModelStatus.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: true,
            supportsAudio: true,
            supportsThinking: false,
            supportsTools: true,
          ),
        ),
      ];

      for (final (String label, double width, double height) in viewports) {
        await tester.binding.setSurfaceSize(Size(width, height));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const ConfigLoadStateBanner(
                          forcedState: SettingsLoadFailed(
                            error: ConfigStoreUnavailable(
                              reason:
                                  'Native config store offline; showing cached snapshot',
                            ),
                          ),
                        ),
                        const SizedBox(height: 12),
                        AllowedModelsCard(
                          initialModels: sampleModels,
                          forcedState: ModelCatalogueLoadState.loaded,
                          isModelAllowed: (String id) =>
                              id == 'edge0-35b-a3b-q4k',
                          onToggleModel: (String id, bool allowed) {},
                        ),
                        const SizedBox(height: 12),
                        const AutoresumePolicyCard(
                          forcedPolicy: AutoresumePolicy.resumePrompt,
                          stalledRuns: <StalledRunBannerItem>[
                            StalledRunBannerItem(
                              runId: 'run-audit-1',
                              conversationTitle: 'Rust MoE Kernel Optimization',
                              lifecycleState: 'stalled',
                            ),
                          ],
                        ),
                        const SizedBox(height: 12),
                        const DefaultSessionModeCard(
                          initialMode: SessionExecutionMode.standard,
                        ),
                        const SizedBox(height: 12),
                        TtsResponseModeCard(
                          selectedMode: TtsResponseMode.whenInputWasStt,
                          onSelectMode: (TtsResponseMode _) {},
                        ),
                        const SizedBox(height: 12),
                        BackendPicker(
                          isRemote: true,
                          selectedMode: InferenceBackendMode.remoteServer,
                          remoteUrl:
                              'https://generativelanguage.googleapis.com',
                          bearerToken: 'AIzaSySampleKeyForVisualAudit12345',
                          onUrlChanged: (String _) {},
                          onTokenChanged: (String _) {},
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

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          repaintKey,
          'session_voice_and_backend_$label.png',
        );
      }
    },
  );

  testWidgets(
    'Visual audit of PolicySettingsScreen and SecurityPermissionsScreen across desktop, tablet, phone, and ultra-narrow viewports',
    (WidgetTester tester) async {
      final List<(String, double, double)> viewports =
          <(String, double, double)>[
        ('desktop', 1280, 1850),
        ('tablet', 800, 1950),
        ('phone', 390, 2250),
        ('ultra_narrow', 320, 2450),
      ];

      for (final (String label, double width, double height) in viewports) {
        await tester.binding.setSurfaceSize(Size(width, height));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey policyRepaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: policyRepaintKey,
                child: const PolicySettingsScreen(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          policyRepaintKey,
          'policy_settings_screen_$label.png',
        );

        final GlobalKey securityRepaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: securityRepaintKey,
                child: const SecurityPermissionsScreen(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        if (width < 600) {
          expect(
            find.text(AgentSettingsConstants.securityScreenCompactTitle),
            findsOneWidget,
          );
        }
        await _capturePng(
          tester,
          securityRepaintKey,
          'security_permissions_screen_$label.png',
        );
      }
    },
  );

  testWidgets(
    'PolicyPermissionClass, PolicyToolId, AllowedModelsCard.isSupportedOnCurrentPlatform, and AutoresumePolicyCard stalledRuns wiring work as expected',
    (WidgetTester tester) async {
      expect(
        PolicyPermissionClass.tryFromWireName(
          PolicyPermissionClass.readLocal.wireName,
        ),
        PolicyPermissionClass.readLocal,
      );
      expect(PolicyPermissionClass.tryFromWireName('unknown_class'), isNull);
      expect(
        PolicyToolId.tryFromWireName(PolicyToolId.shell.wireName),
        PolicyToolId.shell,
      );
      for (final (String wire, PolicyToolId expected)
          in <(String, PolicyToolId)>[
        ('file_read', PolicyToolId.fileRead),
        ('file_write', PolicyToolId.fileWrite),
        ('edit_file', PolicyToolId.editFile),
        ('search_files', PolicyToolId.searchFiles),
        ('consult_advisor', PolicyToolId.consultAdvisor),
        ('manage_tasks', PolicyToolId.manageTasks),
        ('memory_get', PolicyToolId.memoryGet),
        ('memory_put', PolicyToolId.memoryPut),
        ('schedule', PolicyToolId.schedule),
        ('spawn_subagent', PolicyToolId.spawnSubagent),
      ]) {
        final PolicyToolId? resolved = PolicyToolId.tryFromWireName(wire);
        expect(resolved, expected);
        expect(resolved!.title, isNotEmpty);
        expect(resolved.subtitle, isNotEmpty);
      }
      expect(PolicyToolId.tryFromWireName('unknown_tool'), isNull);

      const ModelItem mlxModel = ModelItem(
        id: 'qwen-mlx-4bit',
        name: 'Qwen MLX 4-bit',
        description: 'Apple Silicon MLX model',
        sizeBytes: 2000000000,
        status: ModelStatus.ready,
        capabilities: ModelModalityCapabilities(
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      );
      const ModelItem vulkanModel = ModelItem(
        id: 'qwen-vulkan-q4k',
        name: 'Qwen Vulkan Q4_K',
        description: 'Cross-platform Vulkan model',
        sizeBytes: 2000000000,
        status: ModelStatus.ready,
        capabilities: ModelModalityCapabilities(
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      );
      expect(
        AllowedModelsCard.isSupportedOnCurrentPlatform(mlxModel, isWeb: true),
        isFalse,
      );
      expect(
        AllowedModelsCard.isSupportedOnCurrentPlatform(mlxModel, isWeb: false),
        isTrue,
      );
      expect(
        AllowedModelsCard.isSupportedOnCurrentPlatform(
          vulkanModel,
          isWeb: true,
        ),
        isTrue,
      );

      bool resumedAll = false;
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: AutoresumePolicyCard(
                forcedPolicy: AutoresumePolicy.resumePrompt,
                stalledRuns: const <StalledRunBannerItem>[
                  StalledRunBannerItem(
                    runId: 'stalled-1',
                    conversationTitle: 'Pending Task',
                    lifecycleState: 'stalled',
                  ),
                ],
                onResumeAll: () {
                  resumedAll = true;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final Finder resumeButton = find.byKey(
        const Key(ToolActionConstants.resumeAllStalledButtonKey),
      );
      expect(resumeButton, findsOneWidget);
      await tester.tap(resumeButton);
      await tester.pumpAndSettle();
      expect(resumedAll, isTrue);
    },
  );

  testWidgets(
    'AdaptersScreen hyperparameter chips cycle values when tapped, TurnNerdStatsModal shows token/duration summary, and TuneAssistantSheet centers on wide viewports',
    (WidgetTester tester) async {
      tester.view.devicePixelRatio = 1.0;
      tester.view.physicalSize = const Size(1280, 900);
      await tester.binding.setSurfaceSize(const Size(1280, 900));
      addTearDown(() async {
        await tester.binding.setSurfaceSize(null);
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        MaterialApp(
          theme: AppTheme.dark(),
          home: const AdaptersScreen(),
        ),
      );
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('finetune_rank_chip')));
      await tester.pumpAndSettle();

      // Verify initial chip labels, Start Fine-Tuning CTA, and removal of unwired _maxSeqLen chip.
      expect(find.text('Rank: 16'), findsOneWidget);
      expect(find.text('Alpha: 32.0'), findsOneWidget);
      expect(find.text('Steps: 8'), findsOneWidget);
      expect(find.byKey(const Key('finetune_max_seq_len_chip')), findsNothing);
      expect(find.textContaining('Seq len:'), findsNothing);
      expect(
        find.text(AdaptersScreenConstants.startFinetuneLabel),
        findsOneWidget,
      );
      expect(find.text('Start Fine-Tuning'), findsOneWidget);

      // Cycle Rank: 16 -> 32 -> 64 -> 8 -> 16
      await tester.tap(find.byKey(const Key('finetune_rank_chip')));
      await tester.pump();
      expect(find.text('Rank: 32'), findsOneWidget);
      await tester.tap(find.byKey(const Key('finetune_rank_chip')));
      await tester.pump();
      expect(find.text('Rank: 64'), findsOneWidget);
      await tester.tap(find.byKey(const Key('finetune_rank_chip')));
      await tester.pump();
      expect(find.text('Rank: 8'), findsOneWidget);
      await tester.tap(find.byKey(const Key('finetune_rank_chip')));
      await tester.pump();
      expect(find.text('Rank: 16'), findsOneWidget);

      // Cycle Alpha: 32.0 -> 64.0 -> 16.0
      await tester.tap(find.byKey(const Key('finetune_alpha_chip')));
      await tester.pump();
      expect(find.text('Alpha: 64.0'), findsOneWidget);
      await tester.tap(find.byKey(const Key('finetune_alpha_chip')));
      await tester.pump();
      expect(find.text('Alpha: 16.0'), findsOneWidget);

      // Cycle Steps: 8 -> 16 -> 32 -> 64 -> 8
      await tester.tap(find.byKey(const Key('finetune_steps_chip')));
      await tester.pump();
      expect(find.text('Steps: 16'), findsOneWidget);
      await tester.tap(find.byKey(const Key('finetune_steps_chip')));
      await tester.pump();
      expect(find.text('Steps: 32'), findsOneWidget);
      await tester.tap(find.byKey(const Key('finetune_steps_chip')));
      await tester.pump();
      expect(find.text('Steps: 64'), findsOneWidget);
      await tester.tap(find.byKey(const Key('finetune_steps_chip')));
      await tester.pump();
      expect(find.text('Steps: 8'), findsOneWidget);

      // Verify TurnNerdStatsModal token & duration telemetry line
      await tester.pumpWidget(
        MaterialApp(
          theme: AppTheme.dark(),
          home: const Scaffold(
            body: TurnNerdStatsModal(
              stats: MessageStats(
                modelId: 'edge0-8b',
                promptTokens: 164,
                completionTokens: 62,
                totalTokens: 226,
                totalDuration: Duration(milliseconds: 1450),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('turn_nerd_stats_token_summary')),
        findsOneWidget,
      );
      expect(
        find.text('164 in + 62 out = 226 tok · 1450 ms'),
        findsOneWidget,
      );

      // Verify TuneAssistantSheet is horizontally centered on wide viewport
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(
              body: TuneAssistantSheet(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      final Rect sheetRect = tester.getRect(
        find.byKey(const Key('tune_assistant_sheet')),
      );
      expect(sheetRect.left, greaterThan(200.0));
      expect(
        (sheetRect.center.dx - 640.0).abs(),
        lessThanOrEqualTo(1.0),
      );
    },
  );
}
