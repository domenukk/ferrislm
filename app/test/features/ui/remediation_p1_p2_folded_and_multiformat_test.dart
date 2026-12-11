import 'dart:io';

import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/features/activity/widgets/activity_drawer_row.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_actions_bar.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_model_badge.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_input_capsule.dart';
import 'package:ferrislm_app/src/features/model/domain/hub_model_info_sheet_dto.dart'
    as frb_model;
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_info_sheet.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/hub_model_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/terminal/widgets/terminal_command_block_card.dart';
import 'package:ferrislm_app/src/features/terminal/widgets/terminal_header_bar.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart' show ModelStatus;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

void main() {
  group('P1 Multi-Format Strata/GGUF Sizing & Model Info Data', () {
    test(
      'registerLocalDiskModel includes experts.bin, experts.strx, and .gguf weights in totalBytes and rejects standalone .bin',
      () async {
        final Directory tmpDir =
            await Directory.systemTemp.createTemp('flm_strata_sizing_');
        addTearDown(() async {
          if (await tmpDir.exists()) {
            await tmpDir.delete(recursive: true);
          }
        });

        final MockBackendService backend = MockBackendService();
        final ModelManagerNotifier notifier = ModelManagerNotifier(backend);
        addTearDown(notifier.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 20));

        // 1. Strata pack directory with model-skeleton.gguf + native_experts.txt + experts.bin
        final Directory strataBinDir =
            await Directory('${tmpDir.path}/gpt-oss-120b-strata').create();
        await File('${strataBinDir.path}/model-skeleton.gguf')
            .writeAsBytes(List<int>.filled(64, 1));
        await File('${strataBinDir.path}/native_experts.txt')
            .writeAsString('layer0');
        await File('${strataBinDir.path}/experts.bin')
            .writeAsBytes(List<int>.filled(512, 2));

        final bool binPackOk =
            await notifier.registerLocalDiskModel(strataBinDir.path);
        expect(binPackOk, isTrue);
        expect(notifier.state.activeModelId, equals(strataBinDir.path));
        expect(
          notifier.state.activeModel.sizeBytes,
          equals(64 + 512),
          reason: 'Strata pack must sum skeleton .gguf + experts.bin',
        );

        // Selecting model-skeleton.gguf directly resolves to parent Strata pack with full bytes
        final bool skeletonFileOk = await notifier.registerLocalDiskModel(
          '${strataBinDir.path}/model-skeleton.gguf',
        );
        expect(skeletonFileOk, isTrue);
        expect(notifier.state.activeModelId, equals(strataBinDir.path));
        expect(notifier.state.activeModel.sizeBytes, equals(64 + 512));

        // 2. Strata pack directory with model-skeleton.gguf + experts.strx
        final Directory strataStrxDir =
            await Directory('${tmpDir.path}/frontier-145b-a12b-strx').create();
        await File('${strataStrxDir.path}/model-skeleton.gguf')
            .writeAsBytes(List<int>.filled(128, 3));
        await File('${strataStrxDir.path}/experts.strx')
            .writeAsBytes(List<int>.filled(1024, 4));

        final bool strxPackOk =
            await notifier.registerLocalDiskModel(strataStrxDir.path);
        expect(strxPackOk, isTrue);
        expect(
          notifier.state.activeModel.sizeBytes,
          equals(128 + 1024),
          reason: 'Strata .strx pack must sum skeleton .gguf + experts.strx',
        );

        // 3. Standalone PyTorch .bin directory remains rejected
        final Directory pytorchDir =
            await Directory('${tmpDir.path}/legacy_pytorch').create();
        await File('${pytorchDir.path}/pytorch_model.bin')
            .writeAsBytes(List<int>.filled(32, 5));
        final bool pytorchOk =
            await notifier.registerLocalDiskModel(pytorchDir.path);
        expect(pytorchOk, isFalse);
      },
    );

    test(
      'ModelDetailedInfoData reads probed residentMinBytes without disk*1.18, never fakes SafeTensors/32768/isPinnedOfficial on Strata or GGUF, and parses 120B/145B structurally',
      () {
        // Probed 72 GB Strata pack with 4.2 GB resident floor
        const ModelItem probedStrata = ModelItem(
          id: '/models/frontier-145b-a12b-strata',
          name: 'frontier-145b-a12b-strata',
          description: 'Local Strata checkpoint',
          sizeBytes: 72000000000,
          residentMinBytes: 4200000000,
          localPath: '/models/frontier-145b-a12b-strata',
          providerLabel: 'Local',
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        );

        final ModelDetailedInfoData strataInfo =
            ModelDetailedInfoData.fromCatalogueModel(probedStrata);
        expect(strataInfo.checkpointFormat,
            equals(CheckpointFormatKind.strataPack));
        expect(strataInfo.estimatedRamBytes, equals(4200000000));
        expect(strataInfo.parameterCountLabel, equals('145B'));
        expect(strataInfo.activeParamsLabel, equals('A12B'));
        expect(strataInfo.quantizationScheme, isNot(contains('SafeTensors')));
        expect(strataInfo.compatibilityBadge, equals('Streamed Pack'));
        expect(strataInfo.contextLengthTokens, isNull);
        expect(strataInfo.isPinnedOfficial, isFalse);

        // Unprobed 70 GB Strata pack must NOT fabricate diskBytes * 1.18 (~82.6 GB)
        const ModelItem unprobedStrata = ModelItem(
          id: '/models/gpt-oss-120b-strata',
          name: 'gpt-oss-120b-strata',
          description: 'Streamed MoE checkpoint',
          sizeBytes: 70000000000,
          localPath: '/models/gpt-oss-120b-strata',
          providerLabel: 'Local',
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: false,
            supportsTools: true,
          ),
        );
        final ModelDetailedInfoData unprobedInfo =
            ModelDetailedInfoData.fromCatalogueModel(unprobedStrata);
        expect(unprobedInfo.estimatedRamBytes, equals(0));
        expect(unprobedInfo.parameterCountLabel, equals('120B'));

        // Standalone GGUF model resolves GGUF format & Q4_K_M without SafeTensors fallback
        const ModelItem ggufModel = ModelItem(
          id: '/models/open-120b-Q4_K_M.gguf',
          name: 'open-120b-Q4_K_M.gguf',
          description: 'Local GGUF checkpoint',
          sizeBytes: 64000000000,
          localPath: '/models/open-120b-Q4_K_M.gguf',
          providerLabel: 'Local',
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: false,
            supportsTools: false,
          ),
        );
        final ModelDetailedInfoData ggufInfo =
            ModelDetailedInfoData.fromCatalogueModel(ggufModel);
        expect(ggufInfo.checkpointFormat, equals(CheckpointFormatKind.gguf));
        expect(ggufInfo.quantizationScheme, equals('Q4_K_M'));
        expect(ggufInfo.quantizationScheme, isNot(contains('SafeTensors')));
        expect(ggufInfo.compatibilityBadge, equals('GGUF'));
        expect(ggufInfo.parameterCountLabel, equals('120B'));
        expect(ggufInfo.contextLengthTokens, isNull);
        expect(ggufInfo.isPinnedOfficial, isFalse);
      },
    );

    testWidgets(
      'HubModelCard renders 120B/145B params and Strata/GGUF format badges structurally, and MessageModelBadge maps large scales dynamically',
      (WidgetTester tester) async {
        final HubModelSummaryDto strataHub = HubModelSummaryDto(
          repoId: 'community/open-145B-A12B-Strata',
          author: 'community',
          modelName: 'open-145B-A12B-Strata',
          downloads: 12000,
          likes: 340,
          trendingScore: 45.0,
          parameterCount: 145000000000,
          formattedParams: '',
          estimatedDiskBytes: 74000000000,
          tags: const <String>['strata', 'moe'],
          isPinnedOfficial: false,
        );
        final HubModelSummaryDto ggufHub = HubModelSummaryDto(
          repoId: 'community/open-120B-Q4_K_M-GGUF',
          author: 'community',
          modelName: 'open-120B-Q4_K_M-GGUF',
          downloads: 8000,
          likes: 210,
          trendingScore: 30.0,
          formattedParams: 'Unknown',
          estimatedDiskBytes: 65000000000,
          tags: const <String>['gguf'],
          isPinnedOfficial: false,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  HubModelCard(item: strataHub, onActionPressed: () {}),
                  HubModelCard(item: ggufHub, onActionPressed: () {}),
                  const MessageModelBadge(
                    binding: MessageModelBinding(
                      modelId: 'community/open-145B-A12B-Strata',
                      backend: 'local',
                      reason: 'auto',
                      resolvedAtMs: 0,
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(
            const Key(
                'hub_format_badge_community/open-145B-A12B-Strata_strata'),
          ),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key('hub_format_badge_community/open-120B-Q4_K_M-GGUF_gguf'),
          ),
          findsOneWidget,
        );
        expect(find.text('145B · A12B'), findsOneWidget);
        expect(find.text('120B'), findsOneWidget);

        final OnboardingSvgIcon badgeIcon = tester.widget<OnboardingSvgIcon>(
          find.descendant(
            of: find.byType(MessageModelBadge),
            matching: find.byType(OnboardingSvgIcon),
          ),
        );
        expect(badgeIcon.glyph, equals(OnboardingSvgGlyph.tierXLarge));
      },
    );
  });

  group('P1 Folded Pixel Fold (360 dp) Zero-Overflow & Header Deduplication',
      () {
    testWidgets(
      'ComposerInputCapsule with streaming Pause+Stop+Queue fits cleanly at 360 dp folded phone width with 38 dp borderless buttons',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final TextEditingController controller =
            TextEditingController(text: 'Queue follow-up prompt');
        final FocusNode focusNode = FocusNode();
        addTearDown(() {
          controller.dispose();
          focusNode.dispose();
        });

        await tester.pumpWidget(
          MaterialApp(
            home: MediaQuery(
              data: const MediaQueryData(size: Size(360, 780)),
              child: Scaffold(
                body: Align(
                  alignment: Alignment.bottomCenter,
                  child: ComposerInputCapsule(
                    controller: controller,
                    focusNode: focusNode,
                    isFocused: true,
                    areLeadingActionsCollapsed: false,
                    isRecordingVoice: false,
                    inlineShellMode: false,
                    isStreaming: true,
                    isTurnPaused: false,
                    hasReadyModel: true,
                    hasAttachments: false,
                    canSubmit: true,
                    onUnfold: () {},
                    onFold: () {},
                    onAttachFile: () {},
                    onToggleVoice: () {},
                    onOpenSlashSheet: () {},
                    onExitShellMode: () {},
                    onTextChanged: (_) {},
                    onSend: () {},
                    onQueue: () {},
                    onStop: () {},
                    onTogglePauseTurn: () {},
                    onVerticalSwipe: (_) {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Size pauseSize = tester.getSize(
          find.byKey(const Key(ComposerConstants.pauseResumeButtonKey)),
        );
        final Size stopSize = tester.getSize(
          find.byKey(const Key(ComposerConstants.stopButtonKey)),
        );
        final Size queueSize = tester.getSize(
          find.byKey(const Key(ComposerConstants.queueButtonKey)),
        );
        expect(pauseSize.width, equals(38.0));
        expect(stopSize.width, equals(38.0));
        expect(queueSize.width, equals(38.0));
      },
    );

    testWidgets(
      'ModelInfoSheet deduplicates title/Local author and renders shards header without RenderFlex overflow at 360 dp',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const ModelItem duplicateLocalModel = ModelItem(
          id: 'gpt-oss-120b-strata',
          name: 'gpt-oss-120b-strata',
          description: '',
          sizeBytes: 70000000000,
          providerLabel: 'Local',
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        );
        final ModelDetailedInfoData info =
            ModelDetailedInfoData.fromCatalogueModel(
          duplicateLocalModel,
          repoFiles: List<frb_model.HubModelShardFileDto>.generate(
            12,
            (int idx) => frb_model.HubModelShardFileDto(
              path: 'model-000${idx + 1}-of-0012.safetensors',
              sizeBytes: 5000000000,
              kind: 'weights',
            ),
          ),
        );
        // Also test explicit Local/Local deduplication directly
        final ModelDetailedInfoData localDupInfo = ModelDetailedInfoData(
          repoId: 'my-local-model',
          modelName: 'my-local-model',
          author: 'Local',
          architectureFamily: 'transformer',
          parameterCountLabel: '120B',
          quantizationScheme: 'Strata Streamed MoE',
          contextLengthTokens: null,
          estimatedDiskBytes: 70000000000,
          estimatedRamBytes: 0,
          deviceFitBadge: 'Streamed MoE',
          compatibilityBadge: 'Local',
          checkpointFormat: CheckpointFormatKind.strataPack,
          downloads: 0,
          likes: 0,
          trendingScore: 0.0,
          isPinnedOfficial: false,
          capabilityBadges: const <HubModelCapabilityBadge>[],
          shardFiles: info.shardFiles,
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: MediaQuery(
                data: const MediaQueryData(size: Size(360, 780)),
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12.0),
                    child: ModelInfoSheet(
                      info: localDupInfo,
                      description: 'Local test checkpoint.',
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        // No duplicate repoId when equal to modelName
        expect(find.byKey(const Key('model_info_sheet_repo_id')), findsNothing);
        expect(find.text('my-local-model'), findsOneWidget);
        // Deduplicated Local author/compatibility (never "Local · Local")
        final Text authorText = tester.widget<Text>(
          find.byKey(const Key('model_info_sheet_author')),
        );
        expect(authorText.data, equals('Publisher: Local'));
        expect(authorText.data, isNot(contains('Local · Local')));
        // Unprobed Strata pack displays Streamed rather than 0 B or disk*1.18
        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('model_info_ram_estimate_value')),
              )
              .data,
          equals('Est. RAM: Streamed'),
        );
        // Shards header rendered cleanly with zero overflow
        expect(
          find.byKey(const Key('model_info_shard_count_label')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'CollapsedTurnMetaChip formats duration with FormattingUtils.formatDuration and never overflows at narrow width',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 210,
                child: CollapsedTurnMetaChip(
                  messageId: 'm_narrow',
                  stats: const MessageStats(
                    tokensPerSecond: 42.5,
                    totalDuration: Duration(milliseconds: 1420),
                    ttftMs: 120.0,
                    promptTokens: 512,
                    completionTokens: 128,
                    totalTokens: 640,
                  ),
                  onToggleExpand: () {},
                  onOpenStats: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.textContaining('1.4s'), findsOneWidget);
        expect(find.textContaining('1420 ms'), findsNothing);
      },
    );
  });

  group('P2 Tabular Figures & Unfolded Tablet Terminal Tabs', () {
    testWidgets(
      'TerminalHeaderBar horizontally scrolls 6 session tabs on unfolded 730 dp tablet with zero overflow',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(730, 840);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 730,
                child: TerminalHeaderBar(
                  sessionId: 'tab_tablet',
                  cwd: '/workspace/crates/flm-engine/src/vulkan',
                  sessionTabs: const <String>[
                    'sh-1',
                    'py-2',
                    'sh-3',
                    'py-4',
                    'sh-5',
                    'py-6',
                  ],
                  activeEngine: TerminalEngineKind.ptyHost,
                  sharedWithAgent: true,
                  hasEntries: true,
                  onNewSession: () {},
                  onEngineChanged: (_) {},
                  onShareWithAgentChanged: (_) {},
                  onToggleLiveVt100: (_) {},
                  onToggleFoldAll: () {},
                  onClear: () {},
                  onAttachLines: (_) {},
                  onToggleSearch: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(const Key('terminal_session_tabs_scroll_tab_tablet')),
          findsOneWidget,
        );
        expect(find.text('sh-1'), findsOneWidget);
        expect(find.text('py-6'), findsOneWidget);
      },
    );

    testWidgets(
      'MessageActionsBar, ActivityDrawerRow, and MessageTurnMetadataDialog apply FontFeature.tabularFigures() on dynamic readouts',
      (WidgetTester tester) async {
        final ChatMessage msg = ChatMessage(
          id: 'msg_tabfig',
          role: MessageRole.assistant,
          content: 'Benchmarked output.',
          createdAt: DateTime.utc(2026, 11, 28, 9, 0, 0),
          stats: const MessageStats(
            tokensPerSecond: 38.4,
            totalDuration: Duration(milliseconds: 2450),
            ttftMs: 110.0,
            promptTokens: 64,
            completionTokens: 96,
            totalTokens: 160,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Column(
                    children: <Widget>[
                      MessageActionsBar(message: msg),
                      const ActivityDrawerRow(
                        icon: Icons.bolt_rounded,
                        title: 'Generating',
                        subtitle: '38.4 tok/s · 2.5s',
                      ),
                      MessageTurnMetadataDialog(message: msg),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);

        final Text actionsStatsText = tester.widget<Text>(
          find.descendant(
            of: find.byKey(const Key('message_stats_pill_msg_tabfig')),
            matching: find.byType(Text),
          ),
        );
        expect(
          actionsStatsText.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );

        final Text activitySubText = tester.widget<Text>(
          find.descendant(
            of: find.byType(ActivityDrawerRow),
            matching: find.text('38.4 tok/s · 2.5s'),
          ),
        );
        expect(
          activitySubText.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );

        final Text dialogTokText = tester.widget<Text>(
          find.text('38.4 tok/s'),
        );
        expect(
          dialogTokText.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );
      },
    );
  });
}
