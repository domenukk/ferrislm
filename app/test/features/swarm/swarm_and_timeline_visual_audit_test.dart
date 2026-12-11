import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/swarm_constants.dart';
import 'package:ferrislm_app/src/core/constants/timeline_constants.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/swarm/child_focus_view.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/swarm/swarm_models.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_sheet.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditOutputDir = '/tmp/ferrislm_visual_audit';

enum _AuditViewport {
  desktop('desktop', Size(1280, 1080)),
  tablet('tablet', Size(800, 1080)),
  phone('phone', Size(390, 1080)),
  ultraNarrow('ultra_narrow', Size(320, 1080));

  final String slug;
  final Size size;
  const _AuditViewport(this.slug, this.size);
}

class _FixedChatNotifier extends ChatNotifier {
  _FixedChatNotifier(super.backend, ChatState seeded) {
    state = seeded;
  }
}

class _FixedConversationListNotifier extends ConversationListNotifier {
  _FixedConversationListNotifier(
    super.backend,
    ConversationListState seeded,
  ) {
    state = seeded;
  }

  @override
  Future<void> loadConversations() async {}
}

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

Future<void> _captureWidgetPng({
  required WidgetTester tester,
  required GlobalKey boundaryKey,
  required String filename,
}) async {
  await tester.pump(const Duration(milliseconds: 100));
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData == null) {
      return;
    }
    final Uint8List pngBytes = byteData.buffer.asUint8List();
    final Directory dir = Directory(_kAuditOutputDir);
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    final File outFile = File('${dir.path}/$filename');
    await outFile.writeAsBytes(pngBytes, flush: true);
  });
}

RunNodeModel _sampleSwarmTree() {
  return const RunNodeModel(
    runId: SwarmConstants.rootSupervisorId,
    role: 'Primary Orchestrator',
    state: RunStateKind.running,
    priority: RunPriorityKind.interactive,
    tokensUsed: 18420,
    tokenBudget: 32000,
    toolCallsUsed: 9,
    toolCallBudget: 24,
    wallClockMs: 4200,
    latestActivitySnippet:
        'Coordinating security verifier and kernel fuzzer subagents.',
    children: <RunNodeModel>[
      RunNodeModel(
        runId: 'sub_verifier_01',
        parentRunId: SwarmConstants.rootSupervisorId,
        role: 'Rust Sandbox Verifier',
        state: RunStateKind.suspendedBudgetExhausted,
        priority: RunPriorityKind.interactive,
        tokensUsed: 10000,
        tokenBudget: 10000,
        toolCallsUsed: 6,
        toolCallBudget: 8,
        wallClockMs: 3100,
        latestActivitySnippet:
            'cargo test -p flm-sandbox --test net_isolation ... 14 passed',
      ),
      RunNodeModel(
        runId: 'sub_auditor_02',
        parentRunId: SwarmConstants.rootSupervisorId,
        role: 'WGSL Shader Auditor',
        state: RunStateKind.waitingForApproval,
        priority: RunPriorityKind.background,
        tokensUsed: 4120,
        tokenBudget: 8000,
        toolCallsUsed: 3,
        toolCallBudget: 10,
        wallClockMs: 1850,
        latestActivitySnippet:
            'Awaiting approval to write bounds check into flash_attn.wgsl',
      ),
    ],
  );
}

TurnTimelineNode _sampleTimelineRoot() {
  final DateTime baseTime = DateTime.utc(2026, 10, 7, 12, 0);
  return TurnTimelineNode(
    turnId: 'turn_1',
    branchId: 'main',
    promptSnippet: 'User: Audit memory budget planner and add regression tests',
    tokenCostBadge: '1,240 tok',
    touchedFilesCountBadge: 2,
    timestamp: baseTime,
    childrenBranches: <TurnTimelineNode>[
      TurnTimelineNode(
        turnId: 'turn_2',
        branchId: 'main',
        promptSnippet:
            'Assistant: Patched fit_planner.rs and verified 4,096-byte alignment',
        tokenCostBadge: '3,480 tok',
        touchedFilesCountBadge: 4,
        timestamp: baseTime.add(const Duration(minutes: 2)),
        childrenBranches: const <TurnTimelineNode>[],
      ),
      TurnTimelineNode(
        turnId: 'turn_2_alt',
        branchId: 'fork-int4-kv',
        promptSnippet:
            'Assistant: Alternative INT4 KV cache quantization branch',
        tokenCostBadge: '2,910 tok',
        touchedFilesCountBadge: 3,
        timestamp: baseTime.add(const Duration(minutes: 3)),
        childrenBranches: const <TurnTimelineNode>[],
      ),
    ],
  );
}

RewindPlan _sampleRewindPlan() {
  return const RewindPlan(
    mode: RewindMode.restoreAndContinue,
    filesRestored: <FileChange>[
      FileChange(
        path: 'crates/flm-cli/src/backend/fit_planner.rs',
        changeType: FileChangeType.modified,
      ),
      FileChange(
        path: 'crates/flm-cli/tests/test_fit_planner_regression.rs',
        changeType: FileChangeType.added,
      ),
      FileChange(
        path: 'crates/flm-cli/src/legacy_fit_shim.rs',
        changeType: FileChangeType.deleted,
      ),
    ],
    irreversible: <SideEffectRecord>[
      SideEffectRecord(
        kind: SideEffectKind.shellExecution,
        description: 'Executed `cargo test -p flm-cli` in workspace sandbox',
      ),
      SideEffectRecord(
        kind: SideEffectKind.externalMcpCall,
        description: 'Posted status webhook to local notification bridge',
      ),
    ],
  );
}

void main() {
  setUpAll(_loadRealFonts);

  testWidgets(
    'Swarm Supervision, Child Focus, and Budget Grant Dialog render cleanly across 4 viewports',
    (WidgetTester tester) async {
      addTearDown(() => tester.binding.setSurfaceSize(null));
      for (final _AuditViewport vp in _AuditViewport.values) {
        final GlobalKey boundaryKey = GlobalKey();
        await tester.binding.setSurfaceSize(vp.size);

        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: Scaffold(
              body: RepaintBoundary(
                key: boundaryKey,
                child: Column(
                  children: <Widget>[
                    Expanded(
                      flex: 6,
                      child: RunTreeSheet(
                        rootRun: _sampleSwarmTree(),
                        onPause: (_) {},
                        onCancel: (_) {},
                        onSteer: (_) {},
                        onFocus: (_) {},
                        onGrantBudget: (_, __) {},
                      ),
                    ),
                    const Divider(height: 1),
                    Expanded(
                      flex: 4,
                      child: ChildFocusView(
                        childRunId: 'sub_verifier_01',
                        role: 'Rust Sandbox Verifier',
                        liveTranscript: const <String>[
                          '[Rust Sandbox Verifier] state=Suspended priority=Interactive',
                          'Running differential netns isolation suite...',
                        ],
                        onSteer: (_) {},
                        onTakeOver: () {},
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder transcriptTile = find.descendant(
          of: find
              .byKey(const Key(SwarmConstants.collapsibleTranscriptCardKey)),
          matching: find.byType(ExpansionTile),
        );
        if (transcriptTile.evaluate().isNotEmpty) {
          await tester.tap(transcriptTile.first);
          await tester.pumpAndSettle();
        }

        expect(tester.takeException(), isNull);
        await _captureWidgetPng(
          tester: tester,
          boundaryKey: boundaryKey,
          filename: 'swarm_supervision_and_focus_${vp.slug}.png',
        );
      }
    },
  );

  testWidgets(
    'Timeline Sheet, Branch Graph, and Rewind Confirm Dialog render cleanly across 4 viewports',
    (WidgetTester tester) async {
      addTearDown(() => tester.binding.setSurfaceSize(null));
      for (final _AuditViewport vp in _AuditViewport.values) {
        final GlobalKey boundaryKey = GlobalKey();
        await tester.binding.setSurfaceSize(vp.size);

        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: Scaffold(
              body: RepaintBoundary(
                key: boundaryKey,
                child: Column(
                  children: <Widget>[
                    Expanded(
                      flex: 5,
                      child: TimelineSheet(
                        rootNode: _sampleTimelineRoot(),
                        currentTurnId: 'turn_2',
                        isAnonymousMode: true,
                        rewindPreviewState: RewindPreviewState(
                          plan: _sampleRewindPlan(),
                          isAnonymousMode: true,
                        ),
                        onNodeTap: (_) {},
                        onRewindPlanConfirmed: (_) {},
                      ),
                    ),
                    const Divider(height: 1),
                    Expanded(
                      flex: 5,
                      child: SingleChildScrollView(
                        child: RewindConfirmDialog(
                          plan: _sampleRewindPlan(),
                          conversationId: 'conv_audit_18',
                          branchId: 'main',
                          turnId: 'turn_1',
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder compareBtn = find.byKey(
          const Key(TimelineConstants.timelineCompareButtonKey),
        );
        if (compareBtn.evaluate().isNotEmpty) {
          await tester.tap(compareBtn.first);
          await tester.pumpAndSettle();
          expect(
            find.byKey(const Key(TimelineConstants.timelineCompareSummaryKey)),
            findsOneWidget,
          );
        }

        expect(tester.takeException(), isNull);
        await _captureWidgetPng(
          tester: tester,
          boundaryKey: boundaryKey,
          filename: 'timeline_sheet_and_rewind_${vp.slug}.png',
        );
      }
    },
  );

  testWidgets(
    'HistoryAndTimelineScreen renders Conversations and Checkpoints tabs cleanly across 4 viewports',
    (WidgetTester tester) async {
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final DateTime now = DateTime.utc(2026, 10, 7, 14, 0);
      final MockBackendService mockBackend = MockBackendService(
        seedConversations: false,
      );
      final ChatState seededChatState = ChatState(
        messages: <ChatMessage>[
          ChatMessage(
            id: 'msg_1',
            role: MessageRole.user,
            content: 'Verify GGUF v3 32-byte alignment and tokenizer metadata',
            createdAt: now.subtract(const Duration(minutes: 5)),
          ),
          ChatMessage(
            id: 'msg_2',
            role: MessageRole.assistant,
            content:
                'Verified 32-byte tensor alignment and round-trip GGUF loader.',
            createdAt: now.subtract(const Duration(minutes: 4)),
            reasoning: const ReasoningState(
              text: 'Checking GGUF writer padding invariants',
            ),
            stats: const MessageStats(
              promptTokens: 412,
              completionTokens: 288,
              totalTokens: 700,
              tokensPerSecond: 64.5,
              ttftMs: 38.0,
              totalDuration: Duration(milliseconds: 4465),
            ),
            tools: const <ToolExecution>[
              ToolExecution(
                id: 'call_1',
                name: 'run_command',
                rawArgs: '{"cmd":"cargo test -p flm-cli"}',
                lifecycle: ToolLifecycleState.done,
              ),
            ],
          ),
        ],
      );
      final ConversationListState seededConversations = ConversationListState(
        conversations: <ConversationItem>[
          ConversationItem(
            id: 'conv_1',
            title: 'GGUF v3 Alignment Audit',
            activeBranch: 'main',
            preset: 'default',
            createdAt: now.subtract(const Duration(hours: 2)),
            updatedAt: now.subtract(const Duration(minutes: 4)),
            messageCount: 6,
            isPinned: true,
          ),
          ConversationItem(
            id: 'conv_2',
            title: 'Vulkan Subgroup Q4_K Matmul Benchmark',
            activeBranch: 'main',
            preset: 'coder',
            createdAt: now.subtract(const Duration(days: 1)),
            updatedAt: now.subtract(const Duration(hours: 5)),
            messageCount: 14,
          ),
        ],
      );

      for (final _AuditViewport vp in _AuditViewport.values) {
        final GlobalKey boundaryKey = GlobalKey();
        await tester.binding.setSurfaceSize(vp.size);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              chatProvider.overrideWith(
                (ref) => _FixedChatNotifier(mockBackend, seededChatState),
              ),
              conversationListProvider.overrideWith(
                (ref) => _FixedConversationListNotifier(
                  mockBackend,
                  seededConversations,
                ),
              ),
            ],
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: boundaryKey,
                child: const HistoryAndTimelineScreen(
                  initialTab: HistorySubTab.checkpoints,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        await _captureWidgetPng(
          tester: tester,
          boundaryKey: boundaryKey,
          filename: 'history_and_timeline_screen_${vp.slug}.png',
        );
      }
    },
  );
}
