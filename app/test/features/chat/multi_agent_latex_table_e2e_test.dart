import '../../support/test_fonts.dart';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/math/flm_math_view.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/providers/context_budget_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _PinnedModelManagerNotifier extends ModelManagerNotifier {
  final ModelManagerState _pinned;

  _PinnedModelManagerNotifier(super.service, this._pinned) {
    state = _pinned;
  }

  @override
  Future<void> refreshCatalogue() async {
    state = _pinned;
  }

  @override
  Future<void> checkCapabilities() async {
    state = _pinned;
  }
}

class _PinnedChatNotifier extends ChatNotifier {
  _PinnedChatNotifier(super.service, ChatState initial) {
    state = initial;
  }
}

const String _screenshotDir = '/tmp/ferrislm_visual_audit';

Future<void> _loadTestFonts() => loadRealTestFonts();

Future<void> _captureBoundaryScreenshot(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String fileName,
) async {
  await tester.runAsync(() async {
    final Directory dir = Directory(_screenshotDir);
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData != null) {
      final File out = File('${dir.path}/$fileName');
      await out.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    }
  });
}

Future<void> _settleTurn(ProviderContainer container) async {
  const int maxPumps = 500;
  for (int i = 0; i < maxPumps; i++) {
    if (!container.read(chatProvider).isStreaming) return;
    await pumpEventQueue(times: 10);
  }
  fail('Turn did not finish after $maxPumps event queue pumps');
}

const String _richLatexAndTableMarkdown = r'''
## Multi-Tier Scheduler & Mathematical Verification

Inline physics formula $E = mc^2$ and parenthesized Gaussian density \(f(x) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}\) preserve exact surrounding spaces without word-boundary corruption.

$$
\nabla \times \mathbf{E} = -\frac{\partial \mathbf{B}}{\partial t}, \quad \int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi}
$$

| Tier Slot | Active Model | Complexity | Prefill Latency | Routing Policy |
| :--- | :---: | :---: | ---: | :--- |
| **Tiny** | `qwen3-0.6b` | $O(1)$ | `4.2 ms` | Pre-agent triage & direct reply |
| **Small** | `qwen3.5-4b` | $O(N)$ | `18.5 ms` | Default interactive tool loop |
| **Large** | `edge0-35b-a3b` | $O(N \log N)$ | `41.0 ms` | Deep reasoning & in-flight prefill coalescing |
| **Cloud Large** | `cloud:gemini-2.5-pro` | $\mathcal{L}(\theta)$ | `112.0 ms` | Remote frontier escalation |

\[
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

1. **Zero Cross-Talk**: Concurrent agents (`conv_1`, `conv_2`, `conv_3`) keep isolated `ObservationStore` scopes and message trees.
2. **Exact Token Spacing**: Multi-chunk token streams preserve leading and trailing spaces around `code_spans`, $\alpha + \beta$, and links.
''';

/// Exact output captured from running `flm --json run models/minicpm5-2b`
/// (1.42 GB 4-bit Llama model on Vulkan `llvmpipe`).
const String _realMinicpm5OutputMarkdown =
    '## 1. Maxwell-Faraday Equation & Gaussian Density\n\n'
    r"From Faraday's law of induction, a time-varying magnetic field $\mathbf{B}$ induces a curl in the electric field $\mathbf{E}$, and the Gaussian density $f(x)$ integrates to $\sqrt{\pi}$:"
    '\n\n'
    r'$$'
    '\n'
    r'\nabla \times \mathbf{E} = -\frac{\partial \mathbf{B}}{\partial t}'
    '\n'
    r'$$'
    '\n\n'
    r'$$'
    '\n'
    r'f(x) = \frac{1}{\sqrt{2\pi}\sigma} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)'
    '\n'
    r'$$'
    '\n\n'
    'Where:\n'
    r'- $\mu$ is the mean of the distribution'
    '\n'
    r'- $\sigma$ is the standard deviation'
    '\n'
    r'- $\pi$ is the mathematical constant pi'
    '\n\n'
    r'The compact form is $\\frac{1}{\\sqrt{2\\pi}}\\exp\\left(-\\frac{(x-\\mu)^2}{2\\\\sigma^2}\\\\right)$. '
    r'Inline math like $E=mc^2$ reminds us of fundamental principles. Here is the active 5-slot model routing table:'
    '\n\n'
    '| Tier | Model | Latency |\n'
    '|------|-------|---------|\n'
    '| Tiny | `qwen3-0.6b` | `4.2 ms` |\n'
    '| Small | `minicpm5-2b` | `18.5 ms` |\n'
    '| Large | `edge0-35b-a3b` | `41.0 ms` |\n'
    '| Cloud Small | `cloud:gemini-2.5-flash` | `64.0 ms` |\n'
    '| Cloud Large | `cloud:gemini-2.5-pro` | `112.0 ms` |';

void main() {
  setUpAll(() async {
    await _loadTestFonts();
  });

  group('Markdown AST, ResourceLink, LaTeX & GFM Table parsing', () {
    test(
      r'parses inline math ($...$, \(...\)), block math ($$...$$, \[...\]), and GFM tables without dropping spaces',
      () {
        final FlmMdDocument doc =
            RustMarkdownBridge.parseMarkdown(_richLatexAndTableMarkdown);

        expect(doc.blocks.whereType<FlmMdHeadingBlock>(), isNotEmpty);
        final List<FlmMdMathBlock> mathBlocks =
            doc.blocks.whereType<FlmMdMathBlock>().toList();
        expect(mathBlocks.length, equals(2));
        expect(mathBlocks[0].latex, contains(r'\nabla \times \mathbf{E}'));
        expect(mathBlocks[1].latex, contains(r'\text{Attention}(Q, K, V)'));

        final List<FlmMdTableBlock> tables =
            doc.blocks.whereType<FlmMdTableBlock>().toList();
        expect(tables.length, equals(1));
        final FlmMdTableBlock table = tables.first;
        expect(table.header.length, equals(5));
        expect(table.rows.length, equals(4));
        expect(
          table.alignments,
          equals(<TextAlign>[
            TextAlign.left,
            TextAlign.center,
            TextAlign.center,
            TextAlign.right,
            TextAlign.left,
          ]),
        );

        // Verify table cells parse inline math ($O(N \log N)$) and inline code (`qwen3-0.6b`)
        final List<FlmMdInline> row0ModelCell = table.rows[0][1];
        expect(row0ModelCell.whereType<FlmMdCodeInline>().single.code,
            equals('qwen3-0.6b'));
        final List<FlmMdInline> row2ComplexityCell = table.rows[2][2];
        expect(row2ComplexityCell.whereType<FlmMdMathInline>().single.latex,
            equals(r'O(N \log N)'));

        // Verify first paragraph has both $...$ and \(...\) with nested parentheses
        final FlmMdParagraphBlock firstPara =
            doc.blocks.whereType<FlmMdParagraphBlock>().first;
        final List<FlmMdMathInline> inlineMaths =
            firstPara.inlines.whereType<FlmMdMathInline>().toList();
        expect(inlineMaths.length, equals(2));
        expect(inlineMaths[0].latex, equals('E = mc^2'));
        expect(
          inlineMaths[1].latex,
          contains(r'f(x) = \frac{1}{\sqrt{2\pi\sigma^2}}'),
        );

        // Reconstruct plain text around inline math to ensure zero dropped spaces
        final String reconstructed = firstPara.inlines.map((FlmMdInline n) {
          return switch (n) {
            FlmMdTextInline(:final text) => text,
            FlmMdMathInline(:final latex) => '<MATH:$latex>',
            FlmMdCodeInline(:final code) => '`$code`',
            _ => '',
          };
        }).join();
        expect(
          reconstructed,
          contains(
            'Inline physics formula <MATH:E = mc^2> and parenthesized Gaussian density '
            r'<MATH:f(x) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}> '
            'preserve exact surrounding spaces',
          ),
        );
      },
    );

    test(
      'WASM JSON deserialization preserves ResourceLink labels and expands inline math inside Text nodes',
      () {
        final Map<String, dynamic> wasmDocJson = <String, dynamic>{
          'blocks': <dynamic>[
            <String, dynamic>{
              'Paragraph': <String, dynamic>{
                'inlines': <dynamic>[
                  <String, dynamic>{'Text': 'Inspect '},
                  <String, dynamic>{
                    'ResourceLink': <String, dynamic>{
                      'kind': <String, dynamic>{
                        'File': <String, dynamic>{
                          'raw_path': 'crates/flm-chat/src/turn/tier_router.rs',
                          'resolved_path':
                              'crates/flm-chat/src/turn/tier_router.rs',
                          'line': 42,
                        },
                      },
                      'label': 'crates/flm-chat/src/turn/tier_router.rs:42',
                      'raw_text': 'crates/flm-chat/src/turn/tier_router.rs:42',
                    },
                  },
                  <String, dynamic>{
                    'Text':
                        r' where $\alpha + \beta = 1$ and \(g(x) = x^2\) hold.',
                  },
                ],
              },
            },
          ],
        };

        final FlmMdDocument doc = FlmMdDocument.fromJson(wasmDocJson);
        final FlmMdParagraphBlock para =
            doc.blocks.single as FlmMdParagraphBlock;

        final List<FlmMdLinkInline> links =
            para.inlines.whereType<FlmMdLinkInline>().toList();
        expect(links.length, equals(1));
        expect(
          (links.single.children.single as FlmMdTextInline).text,
          equals('crates/flm-chat/src/turn/tier_router.rs:42'),
        );

        final List<FlmMdMathInline> maths =
            para.inlines.whereType<FlmMdMathInline>().toList();
        expect(maths.length, equals(2));
        expect(maths[0].latex, equals(r'\alpha + \beta = 1'));
        expect(maths[1].latex, equals('g(x) = x^2'));
      },
    );
  });

  group('Concurrent multi-agent turns & multi-turn round-trip isolation', () {
    test(
      'runs 3 conversations concurrently and across 2 round-trip turns with zero cross-conversation leakage or missing spaces',
      () async {
        final MockBackendService backend = MockBackendService.instant();

        final String conv1 = await backend.createConversation('default');
        final String conv2 = await backend.createConversation('default');
        final String conv3 = await backend.createConversation('default');

        Future<String> collectDeltas(Stream<TurnEvent> s) async {
          final StringBuffer buf = StringBuffer();
          await for (final TurnEvent ev in s) {
            if (ev is TextDelta) {
              buf.write(ev.text);
            } else if (ev is ToolApprovalRequested) {
              await backend.respondToApproval(
                ev.approvalId,
                ApprovalDecision.allowOnce,
              );
            }
          }
          return buf.toString();
        }

        // Launch 3 concurrent turns across conv1, conv2, and conv3 directly on the backend
        final List<String> round1Outputs = await Future.wait(<Future<String>>[
          collectDeltas(
            backend.send(
              conv1,
              const UserInput(
                text: '[CONV_1_ROUND_1] Explain sparse MoE decoding',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            ),
          ),
          collectDeltas(
            backend.send(
              conv2,
              const UserInput(
                text: '[CONV_2_ROUND_1] Explain Vulkan FlashAttention',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            ),
          ),
          collectDeltas(
            backend.send(
              conv3,
              const UserInput(
                text: '[CONV_3_ROUND_1] Explain Q4_K quantization',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            ),
          ),
        ]);

        for (final String out in round1Outputs) {
          expect(out, isNotEmpty);
          // Check no missing spaces around key phrases in the streamed chunks
          expect(out, contains('sparse **MoE** layer only reads the experts'));
          expect(out, contains('not with the full expert table'));
        }

        // Round 2 (ongoing multi-turn round trip on each conversation)
        final List<String> round2Outputs = await Future.wait(<Future<String>>[
          collectDeltas(
            backend.send(
              conv1,
              const UserInput(
                text: '[CONV_1_ROUND_2] Follow-up for conv_1 only',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            ),
          ),
          collectDeltas(
            backend.send(
              conv2,
              const UserInput(
                text: '[CONV_2_ROUND_2] Follow-up for conv_2 only',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            ),
          ),
          collectDeltas(
            backend.send(
              conv3,
              const UserInput(
                text: '[CONV_3_ROUND_2] Follow-up for conv_3 only',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            ),
          ),
        ]);
        for (final String out in round2Outputs) {
          expect(out, isNotEmpty);
        }

        // Verify persisted conversation trajectories have zero cross-conversation leakage
        final TrajectoryPage page1 =
            await backend.loadMessagesPage(conv1, limit: 50);
        final TrajectoryPage page2 =
            await backend.loadMessagesPage(conv2, limit: 50);
        final TrajectoryPage page3 =
            await backend.loadMessagesPage(conv3, limit: 50);

        final String allConv1Text =
            page1.messages.map((TrajectoryMessage m) => m.content).join('\n');
        final String allConv2Text =
            page2.messages.map((TrajectoryMessage m) => m.content).join('\n');
        final String allConv3Text =
            page3.messages.map((TrajectoryMessage m) => m.content).join('\n');

        expect(allConv1Text, contains('[CONV_1_ROUND_1]'));
        expect(allConv1Text, contains('[CONV_1_ROUND_2]'));
        expect(allConv1Text, isNot(contains('CONV_2')));
        expect(allConv1Text, isNot(contains('CONV_3')));

        expect(allConv2Text, contains('[CONV_2_ROUND_1]'));
        expect(allConv2Text, contains('[CONV_2_ROUND_2]'));
        expect(allConv2Text, isNot(contains('CONV_1')));
        expect(allConv2Text, isNot(contains('CONV_3')));

        expect(allConv3Text, contains('[CONV_3_ROUND_1]'));
        expect(allConv3Text, contains('[CONV_3_ROUND_2]'));
        expect(allConv3Text, isNot(contains('CONV_1')));
        expect(allConv3Text, isNot(contains('CONV_2')));

        // Also verify Riverpod ChatNotifier round-trip + conversation switching preserves isolation
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend)
          ],
        );
        addTearDown(container.dispose);
        final ChatNotifier notifier = container.read(chatProvider.notifier);

        await notifier.loadConversation(conv1);
        expect(
          container
              .read(chatProvider)
              .messages
              .any((ChatMessage m) => m.content.contains('[CONV_1_ROUND_2]')),
          isTrue,
        );
        expect(
          container
              .read(chatProvider)
              .messages
              .any((ChatMessage m) => m.content.contains('CONV_2')),
          isFalse,
        );

        await notifier.sendMessage(
          '[CONV_1_ROUND_3] Third round-trip turn in conv_1',
          const <AttachmentItem>[],
        );
        await _settleTurn(container);

        await notifier.loadConversation(conv2);
        expect(
          container
              .read(chatProvider)
              .messages
              .any((ChatMessage m) => m.content.contains('CONV_1')),
          isFalse,
        );
      },
    );
  });

  group(
      'Visual rendering & screenshot verification for LaTeX, Tables & Multi-Agent UI',
      () {
    test(
      'parses real minicpm5-2b output (including double-escaped \\\\frac and \\\\left...\\\\right) into MathNode AST and GFM table',
      () {
        final FlmMdDocument doc =
            RustMarkdownBridge.parseMarkdown(_realMinicpm5OutputMarkdown);
        final List<FlmMdMathBlock> mathBlocks =
            doc.blocks.whereType<FlmMdMathBlock>().toList();
        expect(mathBlocks.length, equals(2));
        expect(
          mathBlocks[0].latex,
          contains(r'\nabla \times \mathbf{E}'),
        );
        expect(
          mathBlocks[1].latex,
          contains(r'f(x) = \frac{1}{\sqrt{2\pi}\sigma}'),
        );

        final List<FlmMdTableBlock> tables =
            doc.blocks.whereType<FlmMdTableBlock>().toList();
        expect(tables.length, equals(1));
        expect(tables.single.rows.length, equals(5));
      },
    );

    testWidgets(
      'renders inline LaTeX, display LaTeX, and GFM tables cleanly in both streaming and completed states (Desktop 3-pane, Tablet 2-pane & Mobile)',
      (WidgetTester tester) async {
        final ThemeData darkTheme = AppTheme.dark();
        final MockBackendService mockService = MockBackendService.instant();
        const ModelItem activeModelItem = ModelItem(
          id: 'edge0-35b-a3b',
          name: 'edge0-35b-a3b',
          description: 'MoE 35B Checkpoint',
          sizeBytes: 18000000000,
          capabilities: ModelModalityCapabilities(
            supportsVision: true,
            supportsAudio: true,
            supportsThinking: true,
            supportsTools: true,
          ),
          status: ModelStatus.ready,
        );
        const ModelManagerState modelState = ModelManagerState(
          hasVulkan12: true,
          executionPath: ExecutionPath.gpuVulkan,
          catalogueState: ModelCatalogueLoadState.loaded,
          models: <ModelItem>[activeModelItem],
          activeModelId: 'edge0-35b-a3b',
        );
        const ContextBudgetKnown knownBudget = ContextBudgetKnown(
          maxTokens: 32768,
          baseline: BaselineContextBreakdown.zero,
        );

        for (final ({
          String label,
          Size size,
          bool isStreaming,
          String markdown,
          String modelId,
          String reason,
          bool useAdaptiveShell,
          bool openTabletStudio,
        }) config in <({
          String label,
          Size size,
          bool isStreaming,
          String markdown,
          String modelId,
          String reason,
          bool useAdaptiveShell,
          bool openTabletStudio,
        })>[
          (
            label: 'desktop_latex_and_markdown_table_completed',
            size: const Size(1440, 1240),
            isStreaming: false,
            markdown: _richLatexAndTableMarkdown,
            modelId: 'edge0-35b-a3b',
            reason: 'route_to_tier:large',
            useAdaptiveShell: true,
            openTabletStudio: false,
          ),
          (
            label: 'desktop_latex_and_markdown_table_streaming',
            size: const Size(1440, 1240),
            isStreaming: true,
            markdown: _richLatexAndTableMarkdown,
            modelId: 'edge0-35b-a3b',
            reason: 'route_to_tier:large',
            useAdaptiveShell: true,
            openTabletStudio: false,
          ),
          (
            label: 'tablet_latex_and_markdown_table_completed',
            size: const Size(960, 1240),
            isStreaming: false,
            markdown: _richLatexAndTableMarkdown,
            modelId: 'edge0-35b-a3b',
            reason: 'route_to_tier:large',
            useAdaptiveShell: true,
            openTabletStudio: true,
          ),
          (
            label: 'mobile_latex_and_markdown_table_completed',
            size: const Size(390, 1140),
            isStreaming: false,
            markdown: _richLatexAndTableMarkdown,
            modelId: 'edge0-35b-a3b',
            reason: 'route_to_tier:large',
            useAdaptiveShell: false,
            openTabletStudio: false,
          ),
          (
            label: 'mobile_real_minicpm5_2b_output',
            size: const Size(390, 1140),
            isStreaming: false,
            markdown: _realMinicpm5OutputMarkdown,
            modelId: 'minicpm5-2b',
            reason: 'local_vulkan_llvmpipe',
            useAdaptiveShell: false,
            openTabletStudio: false,
          ),
          (
            label: 'desktop_real_minicpm5_2b_output',
            size: const Size(1440, 1240),
            isStreaming: false,
            markdown: _realMinicpm5OutputMarkdown,
            modelId: 'minicpm5-2b',
            reason: 'local_vulkan_llvmpipe',
            useAdaptiveShell: true,
            openTabletStudio: false,
          ),
        ]) {
          await tester.binding.setSurfaceSize(config.size);
          tester.view.physicalSize = config.size * 2.0;
          tester.view.devicePixelRatio = 2.0;

          final GlobalKey repaintKey = GlobalKey();
          final ChatMessage userMsg = ChatMessage(
            id: 'msg_user_1',
            role: MessageRole.user,
            content:
                'Derive the Maxwell-Faraday equation, Gaussian density, and show the active 5-slot model routing table.',
            createdAt: DateTime.utc(2026, 9, 28, 12, 0),
          );
          final ChatMessage assistantMsg = ChatMessage(
            id: 'msg_asst_1',
            role: MessageRole.assistant,
            content: config.markdown,
            createdAt: DateTime.utc(2026, 9, 28, 12, 0, 2),
            isStreaming: config.isStreaming,
            modelBinding: MessageModelBinding(
              modelId: config.modelId,
              backend: 'local_mmap',
              reason: config.reason,
              resolvedAtMs: 1759060802000,
            ),
            stats: const MessageStats(
              tokensPerSecond: 86.0,
              totalDuration: Duration(milliseconds: 2140),
              ttftMs: 112.0,
              totalTokens: 184,
            ),
            reasoning: const ReasoningState(
              text:
                  '1. Tiny pre-agent (`minicpm5-2b`) classified prompt complexity as `Complex`.\n'
                  '2. Executed full LaTeX + Markdown table generation with zero cross-talk.',
              isGenerating: false,
              tokenCount: 48,
              elapsedDuration: Duration(milliseconds: 420),
            ),
            tools: const <ToolExecution>[
              ToolExecution(
                id: 'call_sched_1',
                name: 'calculator',
                rawArgs: '{"expression": "2 * pi * sigma^2"}',
                resultPreview: '6.283185307179586 * sigma^2',
                lifecycle: ToolLifecycleState.done,
                duration: Duration(milliseconds: 12),
              ),
            ],
          );

          final ChatState pinnedChatState = ChatState(
            conversationId: 'conv_1',
            conversationTitle: 'Multi-Tier Scheduler & LaTeX Verification',
            isStreaming: config.isStreaming,
            totalTokens: 184,
            messages: <ChatMessage>[userMsg, assistantMsg],
          );

          await tester.pumpWidget(
            ProviderScope(
              key: ValueKey<String>(config.label),
              overrides: <Override>[
                backendServiceProvider.overrideWithValue(mockService),
                modelManagerProvider.overrideWith(
                  (Ref ref) =>
                      _PinnedModelManagerNotifier(mockService, modelState),
                ),
                chatProvider.overrideWith(
                  (Ref ref) =>
                      _PinnedChatNotifier(mockService, pinnedChatState),
                ),
                contextBudgetProvider.overrideWith((Ref ref) => knownBudget),
                routerProvider.overrideWith(
                  (Ref ref) => AppRouterNotifier()..navigateTo(AppRoute.chat),
                ),
                if (config.openTabletStudio)
                  studioProvider.overrideWith((Ref ref) {
                    final StudioNotifier notifier = StudioNotifier();
                    notifier.openArtifact(
                      ArtifactRecord.initial(
                        id: 'art_routing_spec',
                        kind: ArtifactKind.document,
                        title: 'tier_router_spec.md',
                        content:
                            '# Active 5-Slot Tier Router\n\n- **Tiny**: `qwen3-0.6b`\n- **Small**: `qwen3.5-4b`\n- **Large**: `edge0-35b-a3b`\n- **Cloud Small**: `cloud:gemini-2.5-flash`\n- **Cloud Large**: `cloud:gemini-2.5-pro`',
                      ),
                    );
                    return notifier;
                  }),
              ],
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: darkTheme,
                  home: config.useAdaptiveShell
                      ? const AdaptiveScaffold()
                      : Scaffold(
                          backgroundColor: darkTheme.scaffoldBackgroundColor,
                          body: ListView(
                            padding: const EdgeInsets.symmetric(vertical: 8),
                            children: <Widget>[
                              MessageBubble(message: userMsg),
                              const SizedBox(height: 8),
                              MessageBubble(
                                message: assistantMsg,
                                isLatestAssistant: true,
                              ),
                            ],
                          ),
                        ),
                ),
              ),
            ),
          );

          for (int i = 0; i < 10; i++) {
            await tester.pump(const Duration(milliseconds: 32));
          }

          // Verify FlmDisplayMathView / FlmInlineMathView and GFM Table widgets are rendered in both streaming and completed states
          expect(
            find.byType(FlmDisplayMathView),
            findsWidgets,
            reason:
                'Display LaTeX blocks must render via FlmDisplayMathView in ${config.label}',
          );
          expect(
            find.byType(FlmInlineMathView),
            findsWidgets,
            reason:
                'Inline LaTeX spans must render via FlmInlineMathView in ${config.label}',
          );
          expect(
            find.byType(Table),
            findsWidgets,
            reason:
                'GFM Markdown table must render via Table widget in ${config.label}',
          );

          await _captureBoundaryScreenshot(
            tester,
            repaintKey,
            '${config.label}.png',
          );
        }

        await tester.binding.setSurfaceSize(null);
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      },
    );

    testWidgets(
      'renders multi-step agentic tool calls (python, file_read, edit_file) and executes Python code block in sandbox on Desktop (3-pane) and Mobile',
      (WidgetTester tester) async {
        final ThemeData darkTheme = AppTheme.dark();
        final MockBackendService mockService = MockBackendService.instant();
        const ModelItem activeModelItem = ModelItem(
          id: 'edge0-35b-a3b',
          name: 'edge0-35b-a3b',
          description: 'MoE 35B Checkpoint',
          sizeBytes: 18000000000,
          capabilities: ModelModalityCapabilities(
            supportsVision: true,
            supportsAudio: true,
            supportsThinking: true,
            supportsTools: true,
          ),
          status: ModelStatus.ready,
        );
        const ModelManagerState modelState = ModelManagerState(
          hasVulkan12: true,
          executionPath: ExecutionPath.gpuVulkan,
          catalogueState: ModelCatalogueLoadState.loaded,
          models: <ModelItem>[activeModelItem],
          activeModelId: 'edge0-35b-a3b',
        );
        const ContextBudgetKnown knownBudget = ContextBudgetKnown(
          maxTokens: 32768,
          baseline: BaselineContextBreakdown.zero,
        );

        const String agenticPythonMarkdown =
            r'''Executed 3 agentic steps (`file_read`, `python`, `edit_file`) and verified the benchmark script in the embedded `monty` Python VM:

```python
import sys
import time

def summarize_runtime(samples):
    total = sum(samples)
    avg = total / len(samples)
    peak = max(samples)
    return avg, peak

latencies_ms = [4.2, 3.9, 4.1, 3.8, 4.0, 3.7]
avg_ms, peak_ms = summarize_runtime(latencies_ms)
print(f"Python {sys.version.split()[0]} sandbox ready")
print(f"Mean decode step: {avg_ms:.2f} ms (peak {peak_ms:.2f} ms)")
for idx, val in enumerate(latencies_ms):
    print(f"  step[{idx}] = {val:.2f} ms")
print("Benchmark complete: 0 errors")
print("All assertions passed.")
print("Ready for next workload.")
```

Both `reports/telemetry_report.json` ($\mu = 3.95\text{ ms}$) and `src/config.toml` were updated atomically.''';

        final ChatMessage userMsg = ChatMessage(
          id: 'msg_user_py_1',
          role: MessageRole.user,
          content:
              'Read src/config.toml, run a Python latency analysis over the telemetry samples, and update the threshold.',
          createdAt: DateTime.utc(2026, 9, 28, 12, 10),
        );
        final ChatMessage assistantMsg = ChatMessage(
          id: 'msg_asst_py_1',
          role: MessageRole.assistant,
          content: agenticPythonMarkdown,
          createdAt: DateTime.utc(2026, 9, 28, 12, 10, 3),
          isStreaming: false,
          modelBinding: const MessageModelBinding(
            modelId: 'edge0-35b-a3b',
            backend: 'local_vulkan',
            reason: 'route_to_tier:large · Agentic',
            resolvedAtMs: 1759061403000,
          ),
          stats: const MessageStats(
            tokensPerSecond: 82.4,
            totalDuration: Duration(milliseconds: 1840),
            ttftMs: 98.0,
            totalTokens: 216,
          ),
          reasoning: const ReasoningState(
            text: '1. Read `src/config.toml` via `file_read`.\n'
                '2. Execute `python` (`monty` VM) to compute mean/peak decode latency and write `reports/telemetry_report.json`.\n'
                '3. Patch `src/config.toml` via `edit_file` with verified sha256.',
            isGenerating: false,
            tokenCount: 54,
            elapsedDuration: Duration(milliseconds: 360),
          ),
          tools: const <ToolExecution>[
            ToolExecution(
              id: 'call_py_1',
              name: 'file_read',
              rawArgs: '{"path": "src/config.toml"}',
              resultPreview: 'max_decode_step_ms = 5.0\nport = 8080',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 14),
            ),
            ToolExecution(
              id: 'call_py_2',
              name: 'python',
              rawArgs:
                  '{"code": "import json, statistics\\nsamples = [4.2, 3.9, 4.1, 3.8, 4.0, 3.7]\\nwith open(\'reports/telemetry_report.json\', \'w\') as f:\\n    json.dump({\'mean_ms\': round(statistics.mean(samples), 2), \'peak_ms\': max(samples)}, f)\\nprint(\'PYTHON_VFS_OK mean=3.95 peak=4.20\')"}',
              resultPreview: 'PYTHON_VFS_OK mean=3.95 peak=4.20',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 118),
            ),
            ToolExecution(
              id: 'call_py_3',
              name: 'edit_file',
              rawArgs:
                  '{"path": "src/config.toml", "old_str": "max_decode_step_ms = 5.0", "new_str": "max_decode_step_ms = 4.2"}',
              resultPreview: 'Edited src/config.toml (1 replacement)',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 22),
            ),
          ],
        );

        final ChatState pinnedChatState = ChatState(
          conversationId: 'conv_1',
          conversationTitle: 'Agentic Python & Workspace Pipeline',
          isStreaming: false,
          totalTokens: 216,
          messages: <ChatMessage>[userMsg, assistantMsg],
        );

        for (final ({String label, Size size}) viewport
            in <({String label, Size size})>[
          (
            label: 'desktop_agentic_python_execution',
            size: const Size(1440, 1240),
          ),
          (
            label: 'mobile_agentic_python_execution',
            size: const Size(390, 1140),
          ),
        ]) {
          await tester.binding.setSurfaceSize(viewport.size);
          tester.view.physicalSize = viewport.size * 2.0;
          tester.view.devicePixelRatio = 2.0;

          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: ValueKey<String>(viewport.label),
              overrides: <Override>[
                backendServiceProvider.overrideWithValue(mockService),
                modelManagerProvider.overrideWith(
                  (Ref ref) =>
                      _PinnedModelManagerNotifier(mockService, modelState),
                ),
                chatProvider.overrideWith(
                  (Ref ref) =>
                      _PinnedChatNotifier(mockService, pinnedChatState),
                ),
                contextBudgetProvider.overrideWith((Ref ref) => knownBudget),
                routerProvider.overrideWith(
                  (Ref ref) => AppRouterNotifier()..navigateTo(AppRoute.chat),
                ),
              ],
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: darkTheme,
                  home: const AdaptiveScaffold(),
                ),
              ),
            ),
          );

          for (int i = 0; i < 10; i++) {
            await tester.pump(const Duration(milliseconds: 32));
          }

          // Verify TrajectoryStepGroupCard is rendered with the 3 agentic steps
          expect(find.byType(TrajectoryStepGroupCard), findsOneWidget);

          // Tap `Run` on the Python code block to execute it in the sandbox and open the live output drawer
          final Finder runButton = find.byKey(const Key('code_run_button'));
          expect(runButton, findsOneWidget);
          await tester.ensureVisible(runButton);
          await tester.pump();
          await tester.tap(runButton);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 300));

          expect(
            find.byKey(const Key('code_run_output_drawer')),
            findsOneWidget,
            reason:
                'Python sandbox execution output drawer must appear in ${viewport.label}',
          );

          await _captureBoundaryScreenshot(
            tester,
            repaintKey,
            '${viewport.label}.png',
          );
        }

        await tester.binding.setSurfaceSize(null);
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      },
    );
  });
}
