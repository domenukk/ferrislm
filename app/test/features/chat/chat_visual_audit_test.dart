import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_decision_models.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/compaction_card.dart';
import 'package:ferrislm_app/src/features/chat/presentation/workbench/workbench_drawer_modes.dart';
import 'package:ferrislm_app/src/features/chat/presentation/workbench/workbench_summary_bar.dart';
import 'package:ferrislm_app/src/features/chat/widgets/open_question_card.dart';
import 'package:ferrislm_app/src/features/chat/widgets/terminal_execution_card.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _auditOutputDir = '/tmp/ferrislm_visual_audit';

enum _AuditViewport {
  desktop('desktop', Size(1280, 920)),
  tablet('tablet', Size(800, 920)),
  phone('phone', Size(390, 920)),
  ultraNarrow('ultra_narrow', Size(320, 920));

  const _AuditViewport(this.slug, this.size);
  final String slug;
  final Size size;
}

Future<void> _captureViewportPng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
  final ByteData? byteData =
      await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  expect(byteData, isNotNull);
  final Directory dir = Directory(_auditOutputDir);
  if (!dir.existsSync()) {
    dir.createSync(recursive: true);
  }
  final File file = File('${dir.path}/$filename');
  await file.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
}

Future<void> _pumpAcrossViewports(
  WidgetTester tester, {
  required String surfaceSlug,
  required Widget Function() builder,
}) async {
  for (final _AuditViewport vp in _AuditViewport.values) {
    final GlobalKey boundaryKey =
        GlobalKey(debugLabel: '${surfaceSlug}_${vp.slug}');
    tester.view.physicalSize = vp.size;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    await tester.pumpWidget(
      ProviderScope(
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Scaffold(body: builder()),
          ),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 250));
    await tester.pump(const Duration(milliseconds: 250));
    expect(tester.takeException(), isNull);

    await tester.runAsync(() async {
      await _captureViewportPng(
        tester,
        boundaryKey,
        '${surfaceSlug}_${vp.slug}.png',
      );
    });
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('EmptyChatView renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'chat_empty_view',
      builder: () => const EmptyChatView(),
    );
  });

  testWidgets(
      'Multi-turn MessageBubble and CompactionCard render across 4 viewports',
      (tester) async {
    final userMsg = ChatMessage(
      id: 'msg_u1',
      role: MessageRole.user,
      content: 'Audit crates/alm-tools/src/registry.rs and check token budget.',
      createdAt: DateTime.utc(2026, 10, 7, 17, 0),
    );
    final assistantMsg = ChatMessage(
      id: 'msg_a1',
      role: MessageRole.assistant,
      content:
          '### Registry Audit Summary\n\n- Verified **38 tools** registered with strict schema validation.\n- Zero untyped fallbacks detected.\n\n```rust\npub const MAX_TOOL_OUTPUT_BYTES: usize = 32_768;\n```',
      createdAt: DateTime.utc(2026, 10, 7, 17, 1),
      reasoning: const ReasoningState(
        text:
            'Inspecting crates/alm-tools/src/registry.rs and checking schema invariants.',
        isGenerating: false,
        isCollapsed: true,
        elapsedDuration: Duration(milliseconds: 840),
      ),
      tools: const <ToolExecution>[
        ToolExecution(
          id: 'call_1',
          name: 'read_file',
          rawArgs: '{"path":"crates/alm-tools/src/registry.rs"}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: 'Read 214 lines from crates/alm-tools/src/registry.rs',
          duration: Duration(milliseconds: 42),
        ),
      ],
      stats: const MessageStats(
        tokensPerSecond: 64.2,
        totalDuration: Duration(milliseconds: 1420),
        promptTokens: 512,
        completionTokens: 128,
        totalTokens: 640,
      ),
    );

    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'chat_multi_turn_messages',
      builder: () => ListView(
        padding: const EdgeInsets.all(12),
        children: <Widget>[
          CompactionCard.fromInfo(
            info: const CompactionInfo(
              beforeTokens: 28400,
              afterTokens: 6200,
              evictedTurns: 14,
              removedMessages: 28,
              preservedBookmarksCount: 2,
              preservedUserPromptsCount: 4,
              summaryPreview:
                  'Compacted 14 earlier exploration turns while preserving 2 pinned bookmarks and 4 key user decisions.',
            ),
          ),
          const SizedBox(height: 8),
          MessageBubble(
            message: userMsg,
            turnNumber: 1,
            isLatestAssistant: false,
          ),
          const SizedBox(height: 8),
          MessageBubble(
            message: assistantMsg,
            turnNumber: 1,
            isLatestAssistant: true,
          ),
        ],
      ),
    );
  });

  testWidgets('OpenQuestionCard renders across 4 viewports', (tester) async {
    const questionVm = OpenQuestionViewModel(
      questionId: 'qst_audit_1',
      question: 'Which quantization target should we benchmark first?',
      options: <String>[
        '(Recommended) Q4_K_M — balanced 4-bit quantization',
        'Q8_0 — near-lossless 8-bit quantization',
      ],
      contextWhy:
          'Selecting the primary quantization profile for GPU kernel dispatch.',
      questions: <QuestionStepSpec>[
        QuestionStepSpec(
          id: 'quant',
          header: '1. Quantization',
          question: 'Which quantization target should we benchmark first?',
          contextWhy:
              'Selecting the primary quantization profile for GPU kernel dispatch.',
          options: <QuestionOptionItem>[
            QuestionOptionItem(
              label: 'Q4_K_M — balanced 4-bit quantization',
              description:
                  'Fits comfortably in 4 GB VRAM with <1% perplexity delta.',
              isRecommended: true,
            ),
            QuestionOptionItem(
              label: 'Q8_0 — near-lossless 8-bit quantization',
              description: 'Requires 7.5 GB VRAM for 7B parameter weights.',
            ),
          ],
        ),
        QuestionStepSpec(
          id: 'backend',
          header: '2. Backend',
          question: 'Which compute backend should run the benchmark?',
          options: <QuestionOptionItem>[
            QuestionOptionItem(
              label: 'Vulkan (vk-compute)',
              isRecommended: true,
            ),
            QuestionOptionItem(label: 'CPU SIMD fallback'),
          ],
        ),
      ],
    );

    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'chat_open_question_card',
      builder: () => Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(12),
          child: OpenQuestionCard(
            question: questionVm,
            onResolved: (_, __, ___, ____) {},
          ),
        ),
      ),
    );
  });

  testWidgets('TerminalExecutionCard renders across 4 viewports',
      (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'chat_terminal_execution_card',
      builder: () => ListView(
        padding: const EdgeInsets.all(12),
        children: const <Widget>[
          TerminalExecutionCard(
            blockId: TerminalBlockId(42),
            command: 'cargo test -p alm-tools -- --test-threads=2',
            status: TerminalBlockStatus.running,
            outputLines: <String>[
              '   Compiling alm-tools v0.1.0 (/workspace/crates/alm-tools)',
              '    Finished test [unoptimized] target(s) in 1.84s',
              '     Running unittests src/lib.rs',
              'test registry::tests::validates_tool_schemas ... ok',
              'test sandbox::tests::enforces_path_policy ... ok',
            ],
          ),
          SizedBox(height: 8),
          TerminalExecutionCard(
            blockId: TerminalBlockId(43),
            command: 'python3 scripts/lint_hygiene.py',
            status: TerminalBlockStatus.succeeded,
            outputLines: <String>[
              '[OK] 0 files over 1200 lines',
              '[OK] 0 functions over 100 lines',
            ],
          ),
        ],
      ),
    );
  });

  testWidgets('WorkbenchSummaryBar renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'chat_workbench_summary_bar',
      builder: () => Align(
        alignment: Alignment.bottomCenter,
        child: WorkbenchSummaryBar(
          changesCount: 5,
          totalLinesAdded: 184,
          totalLinesRemoved: 62,
          undoTurnCount: 2,
          redoTurnCount: 1,
          subagentsCount: 3,
          completedTodosCount: 7,
          totalTodosCount: 9,
          currentDrawerMode: WorkbenchDrawerMode.diffReview,
          onUndoTurn: () {},
          onRedoTurn: () {},
          onDrawerModeChanged: (_) {},
        ),
      ),
    );
  });
}
