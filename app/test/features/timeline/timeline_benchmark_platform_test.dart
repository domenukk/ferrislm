import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/features/benchmark/providers/model_benchmark_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/platform/capability_gap_card.dart';
import 'package:ferrislm_app/src/features/timeline/branch_graph_view.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_sheet.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _RecordingMockBackendService extends MockBackendService
    with DefaultSlashAndHubCapableMixin
    implements BenchmarkCapableBackendService, SlashCapableBackendService {
  final List<String> executedSlashCommands = <String>[];
  final StreamController<ModelBenchmarkEvent> benchmarkStream =
      StreamController<ModelBenchmarkEvent>.broadcast();
  int cancelBenchmarkCalls = 0;

  @override
  Future<SlashCommandOutcome> executeSlashCommandOnBackend(
    String convId,
    String cmd,
  ) async {
    executedSlashCommands.add(cmd);
    return const SlashCommandOutcome.message(text: 'Rewound');
  }

  @override
  Stream<ModelBenchmarkEvent> runModelBenchmark(ModelBenchmarkConfig config) {
    return benchmarkStream.stream;
  }

  @override
  Future<bool> cancelModelBenchmark() async {
    cancelBenchmarkCalls += 1;
    return true;
  }
}

void main() {
  setUp(ModalGate.resetForTesting);

  group('TimelineSheet & HistoryAndTimelineScreen Rewind Target', () {
    testWidgets(
      'TimelineSheet invokes onNodeRewindConfirmed with the long-pressed node (not currentTurnId)',
      (WidgetTester tester) async {
        final DateTime epoch =
            DateTime.fromMillisecondsSinceEpoch(0, isUtc: true);
        final TurnTimelineNode turn3 = TurnTimelineNode(
          turnId: 'turn_3',
          branchId: 'main',
          promptSnippet: 'Assistant: Final answer',
          tokenCostBadge: '40 tok',
          touchedFilesCountBadge: 1,
          timestamp: epoch,
          childrenBranches: const <TurnTimelineNode>[],
        );
        final TurnTimelineNode turn2 = TurnTimelineNode(
          turnId: 'turn_2',
          branchId: 'main',
          promptSnippet: 'Assistant: Intermediate patch',
          tokenCostBadge: '25 tok',
          touchedFilesCountBadge: 1,
          timestamp: epoch,
          childrenBranches: <TurnTimelineNode>[turn3],
        );
        final TurnTimelineNode turn1 = TurnTimelineNode(
          turnId: 'turn_1',
          branchId: 'main',
          promptSnippet: 'User: Initial prompt',
          tokenCostBadge: '10 tok',
          touchedFilesCountBadge: 0,
          timestamp: epoch,
          childrenBranches: <TurnTimelineNode>[turn2],
        );

        expect(
          turn1.flatten().map((n) => n.turnId).toList(),
          equals(<String>['turn_1', 'turn_2', 'turn_3']),
        );

        TurnTimelineNode? confirmedNode;
        RewindPlan? confirmedPlan;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: TimelineSheet(
                rootNode: turn1,
                currentTurnId: 'turn_3',
                rewindPreviewState: const RewindPreviewState(
                  plan: RewindPlan(
                    mode: RewindMode.continueOnly,
                    filesRestored: <FileChange>[],
                    irreversible: <SideEffectRecord>[],
                  ),
                ),
                onNodeRewindConfirmed:
                    (TurnTimelineNode node, RewindPlan plan) {
                  confirmedNode = node;
                  confirmedPlan = plan;
                },
              ),
            ),
          ),
        );

        await tester.longPress(find.text('User: Initial prompt'));
        await tester.pumpAndSettle();

        expect(find.byType(RewindConfirmDialog), findsOneWidget);
        await tester.tap(find.byKey(const Key('rewind_confirm_button')));
        await tester.pumpAndSettle();

        expect(confirmedNode, isNotNull);
        expect(confirmedNode!.turnId, equals('turn_1'));
        expect(confirmedPlan?.mode, equals(RewindMode.continueOnly));
      },
    );

    testWidgets(
      'HistoryAndTimelineScreen quick timeline sheet rewinds to long-pressed turn and populates real RewindPlan',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final _RecordingMockBackendService backend =
            _RecordingMockBackendService();
        final String fileDiffResult = jsonEncode(<String, Object?>{
          'visualization': <String, Object?>{
            'kind': 'file_diff',
            'path': 'src/lib.rs',
            'before_content': 'fn old() {}\n',
            'after_content': 'fn updated() {}\n',
            'unified_diff': '@@ -1 +1 @@\n-fn old() {}\n+fn updated() {}',
            'hunks': <Object?>[],
            'lines_added': 1,
            'lines_removed': 1,
            'can_revert': true,
          },
        });

        final List<ChatMessage> messages = <ChatMessage>[
          ChatMessage(
            id: 'm1',
            role: MessageRole.user,
            content: 'First user turn',
            createdAt: DateTime.utc(2026, 1, 1),
          ),
          ChatMessage(
            id: 'm2',
            role: MessageRole.assistant,
            content: 'Second assistant turn',
            tools: <ToolExecution>[
              ToolExecution(
                id: 't1',
                name: 'edit_file',
                rawArgs: '{"path":"src/lib.rs"}',
                resultPreview: fileDiffResult,
              ),
              const ToolExecution(
                id: 't2',
                name: 'shell',
                rawArgs: '{"cmd":"cargo check"}',
              ),
            ],
            createdAt: DateTime.utc(2026, 1, 1, 0, 1),
          ),
          ChatMessage(
            id: 'm3',
            role: MessageRole.user,
            content: 'Third user turn',
            createdAt: DateTime.utc(2026, 1, 1, 0, 2),
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
              routerProvider.overrideWith(
                (ref) => AppRouterNotifier()..navigateTo(AppRoute.history),
              ),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(backend)
                  ..state = ChatState(
                    conversationId: 'conv_test',
                    messages: messages,
                  ),
              ),
            ],
            child: const MaterialApp(
              home: HistoryAndTimelineScreen(
                initialTab: HistorySubTab.checkpoints,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Turn 2 has 1 file-touching tool (edit_file) and 1 shell tool; badge should say "1 file", not "2 files".
        expect(find.text('1 file'), findsOneWidget);
        expect(find.text('2 files'), findsNothing);

        // Open quick timeline sheet via ModalGate
        await tester.tap(
          find.byKey(const Key('history_open_timeline_sheet_button')),
        );
        await tester.pumpAndSettle();
        expect(find.byType(TimelineSheet), findsOneWidget);

        // Long press turn_1 (NOT activeTurnId turn_3)
        await tester.longPress(
          find.descendant(
            of: find.byType(TimelineSheet),
            matching: find.textContaining('First user turn'),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(RewindConfirmDialog), findsOneWidget);
        expect(find.text('src/lib.rs'), findsOneWidget);
        expect(find.textContaining('shell'), findsOneWidget);

        await tester.tap(find.byKey(const Key('rewind_confirm_button')));
        await tester.pumpAndSettle();

        expect(
          backend.executedSlashCommands,
          contains('/rewind 2 conversation'),
        );
      },
    );

    testWidgets(
      'BranchGraphView clamps depth indentation on 390px phone so deep forks never crush cards',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final DateTime epoch =
            DateTime.fromMillisecondsSinceEpoch(0, isUtc: true);
        TurnTimelineNode current = TurnTimelineNode(
          turnId: 'turn_10',
          branchId: 'b10',
          promptSnippet: 'Deep leaf node',
          tokenCostBadge: '5 tok',
          touchedFilesCountBadge: 0,
          timestamp: epoch,
          childrenBranches: const <TurnTimelineNode>[],
        );
        for (int i = 9; i >= 1; i--) {
          current = TurnTimelineNode(
            turnId: 'turn_$i',
            branchId: 'b$i',
            promptSnippet: 'Fork $i',
            tokenCostBadge: '5 tok',
            touchedFilesCountBadge: 0,
            timestamp: epoch,
            childrenBranches: <TurnTimelineNode>[
              current,
              TurnTimelineNode(
                turnId: 'turn_${i}_sib',
                branchId: 'b${i}_sib',
                promptSnippet: 'Sibling $i',
                tokenCostBadge: '5 tok',
                touchedFilesCountBadge: 0,
                timestamp: epoch,
                childrenBranches: const <TurnTimelineNode>[],
              ),
            ],
          );
        }

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: BranchGraphView(
                  rootNode: current,
                  activeTurnId: 'turn_10',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        final Finder leafCard = find.ancestor(
          of: find.text('Deep leaf node'),
          matching: find.byType(Card),
        );
        final Size leafSize = tester.getSize(leafCard);
        expect(leafSize.width, greaterThan(250.0));
      },
    );
  });

  group('ModelBenchmarkNotifier RSS/VRAM & Preset State Reset', () {
    test(
      'startBenchmark, setModelId, and selectPreset reset peak RSS/VRAM budgets and stale reports',
      () async {
        final _RecordingMockBackendService backend =
            _RecordingMockBackendService();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(() async {
          await backend.benchmarkStream.close();
          container.dispose();
        });

        final ModelBenchmarkNotifier notifier =
            container.read(modelBenchmarkProvider.notifier);

        final Future<void> run1 = notifier.startBenchmark();
        expect(
          container.read(modelBenchmarkProvider).phase,
          equals(BenchmarkRunPhase.running),
        );

        const ModelBenchmarkReport report1 = ModelBenchmarkReport(
          modelId: 'edge0-8b',
          presetName: 'Quick 16-Token Probe',
          promptTokens: 32,
          decodeTokens: 16,
          warmupTokens: 4,
          prefillTokPerS: 200.0,
          decodeTokPerS: 60.0,
          ttftMs: 10.0,
          itlP10Ms: 10.0,
          itlP50Ms: 12.0,
          itlP90Ms: 14.0,
          itlMpr: 1.1,
          gpuSaturationPct: 85.0,
          peakRssBytes: 900000000,
          peakVramBytes: 500000000,
          phaseBreakdown: <PhaseBreakdownEntry>[],
          residencyReceipt: ResidencyAndMemoryReceipt(
            residencyClass: 'Class A',
            streamMode: 'ZeroIo',
            expertHitRatePct: 100.0,
            slotPoolAdmittedSlots: 32,
            slotPoolCapacitySlots: 32,
            peakRssBytes: 900000000,
            rssBudgetBytes: 8000000000,
            peakVramBytes: 500000000,
            vramBudgetBytes: 4000000000,
          ),
          generatedPreview: 'run 1',
          markdownReceipt: '# run 1',
          jsonReceipt: '{}',
        );
        backend.benchmarkStream
            .add(const ModelBenchmarkCompletedEvent(report1));
        await Future<void>.delayed(Duration.zero);

        ModelBenchmarkSessionState state =
            container.read(modelBenchmarkProvider);
        expect(state.liveRssBytes, equals(900000000));
        expect(state.rssBudgetBytes, equals(8000000000));
        expect(state.liveVramBytes, equals(500000000));
        expect(state.vramBudgetBytes, equals(4000000000));
        expect(state.completedReport, isNotNull);
        expect(state.completedDecodeTokens, equals(16));

        // Selecting a preset clears completedReport and completedDecodeTokens
        notifier.selectPreset(ModelBenchmarkPresetKind.standard64TokenDecode);
        state = container.read(modelBenchmarkProvider);
        expect(state.completedReport, isNull);
        expect(state.completedDecodeTokens, equals(0));

        // Starting a new benchmark resets liveRssBytes, rssBudgetBytes, liveVramBytes, vramBudgetBytes to 0
        unawaited(notifier.startBenchmark());
        state = container.read(modelBenchmarkProvider);
        expect(state.liveRssBytes, equals(0));
        expect(state.rssBudgetBytes, equals(0));
        expect(state.liveVramBytes, equals(0));
        expect(state.vramBudgetBytes, equals(0));
        expect(state.phase, equals(BenchmarkRunPhase.running));

        // Calling setModelId while running cancels benchmark and resets budgets
        notifier.setModelId('qwen3-0.6b');
        state = container.read(modelBenchmarkProvider);
        expect(backend.cancelBenchmarkCalls, equals(1));
        expect(state.rssBudgetBytes, equals(0));
        expect(state.vramBudgetBytes, equals(0));
        expect(state.phase, equals(BenchmarkRunPhase.idle));
        await run1.timeout(
          const Duration(milliseconds: 50),
          onTimeout: () {},
        );
      },
    );
  });

  group('VisionCapabilityGapCard', () {
    testWidgets(
      'VisionCapabilityGapCard renders buttons on a single row on 390px phone without overflow',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: VisionCapabilityGapCard(
                modelName: 'qwen3.5-2b',
                onSwitchModel: () {},
                onRemoveAttachments: () {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Offset removeCenter = tester.getCenter(
          find.text('Remove Image Attachments'),
        );
        final Offset switchCenter = tester.getCenter(
          find.text('Switch to Vision Model'),
        );
        expect((removeCenter.dy - switchCenter.dy).abs(), lessThan(1.0));
        expect(removeCenter.dx, lessThan(switchCenter.dx));
      },
    );
  });
}
